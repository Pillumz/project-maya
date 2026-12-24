// Project Maya - nemochonk
//
// NVS1/NVR1 private AF_UNIX transport.  There is deliberately no TCP path and
// no fallback encoder: a failed request is a failed request.
#include "nc_vision_wire.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <atomic>
#include <cerrno>
#include <deque>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#endif

namespace nc {
namespace {

#if defined(__linux__)
constexpr int32_t  kWireFactor       = 28;
constexpr int32_t  kWireMaxImageSize = 1540;
constexpr int32_t  kWireEmbd         = 3072;
constexpr int32_t  kWireMaxSide      = 16384;
constexpr uint64_t kWireMaxPixels    = UINT64_C(64000000);

using wire_clock = std::chrono::steady_clock;
using wire_time  = wire_clock::time_point;

// All phases of a request share one deadline.  In particular, time spent in
// the bounded queue cannot make a client wait without a bound.
constexpr auto kWireDeadline = std::chrono::seconds(120);
constexpr size_t kWireQueueCapacity = 4;
constexpr int kWirePollSliceMs = 100;

[[noreturn]] void wire_fail(const char * what) { throw error(std::string("vision wire: ") + what); }

void check_image(const rgb_image & image) {
    if (image.width <= 0 || image.height <= 0 || image.width > kWireMaxSide || image.height > kWireMaxSide) {
        wire_fail("invalid original dimensions");
    }
    const uint64_t pixels = static_cast<uint64_t>(static_cast<uint32_t>(image.width)) *
                            static_cast<uint64_t>(static_cast<uint32_t>(image.height));
    if (pixels > kWireMaxPixels) { wire_fail("original image is too large"); }
    const uint64_t bytes = pixels * UINT64_C(3);
    if (bytes > std::numeric_limits<size_t>::max() || image.rgb.size() != static_cast<size_t>(bytes)) {
        wire_fail("RGB size does not match original dimensions");
    }
}

image_size wire_target(const rgb_image & image) {
    const image_size target = vision_target_size(image.width, image.height, kWireFactor, kWireMaxImageSize);
    if (target.width <= 0 || target.height <= 0 || target.width % kWireFactor != 0 ||
        target.height % kWireFactor != 0) {
        wire_fail("invalid Nano target dimensions");
    }
    return target;
}

void put_le32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
    p[2] = static_cast<uint8_t>(v >> 16);
    p[3] = static_cast<uint8_t>(v >> 24);
}

uint32_t get_le32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

void check_client_cancel(const vision_hooks * hooks) {
    if (hooks && hooks->cancel && hooks->cancel()) { throw vision_cancelled(); }
}

using wire_cancel_fn = std::function<bool()>;

// poll is used instead of blocking socket calls so cancellation and listener
// teardown are noticed even when the peer is silent.
void wait_fd(int fd, short events, wire_time deadline, const wire_cancel_fn & cancel) {
    for (;;) {
        if (cancel && cancel()) { throw vision_cancelled(); }
        const wire_time now = wire_clock::now();
        if (now >= deadline) { wire_fail("request deadline expired"); }
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        const int timeout = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(kWirePollSliceMs, left)));
        pollfd pfd{};
        pfd.fd      = fd;
        pfd.events  = events;
        pfd.revents = 0;
        const int r = ::poll(&pfd, 1, timeout);
        if (r < 0) {
            if (errno == EINTR) { continue; }
            wire_fail("poll failed");
        }
        if (r == 0) { continue; }
        if (pfd.revents & POLLNVAL) { wire_fail("invalid socket"); }
        if (pfd.revents & POLLERR) { wire_fail("socket error"); }
        if (pfd.revents & events) { return; }
        // A read-side HUP still lets recv return the final EOF/error.  A
        // write-side HUP is already a failed request.
        if ((pfd.revents & POLLHUP) && (events & POLLIN)) { return; }
    }
}

void read_exact(int fd, uint8_t * data, size_t bytes, wire_time deadline, const wire_cancel_fn & cancel) {
    size_t off = 0;
    while (off < bytes) {
        wait_fd(fd, POLLIN, deadline, cancel);
        const ssize_t n = ::recv(fd, data + off, bytes - off, 0);
        if (n > 0) {
            off += static_cast<size_t>(n);
            continue;
        }
        if (n == 0) { wire_fail("unexpected EOF"); }
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) { continue; }
        wire_fail("read failed");
    }
}

void write_all(int fd, const uint8_t * data, size_t bytes, wire_time deadline, const wire_cancel_fn & cancel) {
    size_t off = 0;
    while (off < bytes) {
        wait_fd(fd, POLLOUT, deadline, cancel);
        const ssize_t n = ::send(fd, data + off, bytes - off, MSG_NOSIGNAL);
        if (n > 0) {
            off += static_cast<size_t>(n);
            continue;
        }
        if (n == 0) { wire_fail("write failed"); }
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) { continue; }
        // MSG_NOSIGNAL keeps a disconnected peer from raising SIGPIPE.
        wire_fail("write failed");
    }
}

// The dimensions determine the request length.  Check bytes which are already
// queued without requiring a half-close; shutdown(SHUT_WR) is still supported.
void check_no_trailing(int fd) {
    uint8_t byte = 0;
    const ssize_t n = ::recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n > 0) { wire_fail("trailing request data"); }
    if (n == 0) { return; }
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) { return; }
    wire_fail("request read failed");
}

bool peer_same_uid(int fd) {
    ucred cred{};
    socklen_t len = sizeof(cred);
    if (::getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) != 0 || len < sizeof(cred)) { return false; }
    return cred.uid == ::geteuid();
}

void require_peer_uid(int fd) {
    if (!peer_same_uid(fd)) { wire_fail("peer is not the effective user"); }
}

// A half-close (the normal end of a request) is not a disconnect.  POLLHUP,
// unlike a zero-length recv, distinguishes a fully closed peer on Linux.
bool peer_disconnected(int fd) {
    pollfd pfd{};
    pfd.fd      = fd;
    pfd.events  = POLLIN;
    pfd.revents = 0;
    const int r = ::poll(&pfd, 1, 0);
    if (r < 0) { return errno != EINTR; }
    if (r == 0) { return false; }
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) { return true; }
    if (pfd.revents & POLLIN) {
        uint8_t byte = 0;
        const ssize_t n = ::recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n > 0) { return true; }  // unexpected additional request data
    }
    return false;
}

void set_nonblocking(int fd) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) { wire_fail("cannot set nonblocking socket"); }
    const int fdflags = ::fcntl(fd, F_GETFD, 0);
    if (fdflags < 0 || ::fcntl(fd, F_SETFD, fdflags | FD_CLOEXEC) < 0) { wire_fail("cannot set close-on-exec socket"); }
}

int make_socket() {
    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { wire_fail("cannot create AF_UNIX socket"); }
    try {
        set_nonblocking(fd);
    } catch (...) {
        ::close(fd);
        throw;
    }
    return fd;
}

struct fd_guard {
    int fd;
    explicit fd_guard(int f) : fd(f) {}
    ~fd_guard() {
        if (fd >= 0) { ::close(fd); }
    }
    void release() { fd = -1; }
    fd_guard(const fd_guard &) = delete;
    fd_guard & operator=(const fd_guard &) = delete;
};

std::string parent_directory(const std::string & path) {
    if (path.empty() || path[0] != '/' || path.back() == '/' || path.find('\0') != std::string::npos) {
        wire_fail("path must be an absolute socket path");
    }
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) { wire_fail("path has no parent directory"); }
    const std::string name = path.substr(slash + 1);
    if (name.empty() || name == "." || name == "..") { wire_fail("invalid socket filename"); }
    return slash == 0 ? std::string("/") : path.substr(0, slash);
}

void validate_parent(const std::string & path) {
    const std::string parent = parent_directory(path);
    if (path.size() >= sizeof(((sockaddr_un *) nullptr)->sun_path)) { wire_fail("socket path is too long"); }
    struct stat st {};
    if (::lstat(parent.c_str(), &st) != 0) { wire_fail("cannot inspect socket directory"); }
    if (!S_ISDIR(st.st_mode) || st.st_uid != ::geteuid() || (st.st_mode & 07777) != 0700) {
        wire_fail("socket directory must be an euid-owned private 0700 directory");
    }
}

void validate_existing_socket(const std::string & path) {
    validate_parent(path);
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) { wire_fail("socket does not exist"); }
    if (!S_ISSOCK(st.st_mode) || st.st_uid != ::geteuid() || (st.st_mode & 07777) != 0600) {
        wire_fail("socket must be an euid-owned 0600 socket");
    }
}

sockaddr_un wire_address(const std::string & path) {
    validate_parent(path);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    return addr;
}

void validate_output(const rgb_image & image, const vision_output & out) {
    const image_size target = wire_target(image);
    const int32_t nx = target.width / kWireFactor;
    const int32_t ny = target.height / kWireFactor;
    if (out.nx != nx || out.ny != ny || out.n_embd != kWireEmbd) {
        wire_fail("encoder returned incompatible Nano output dimensions");
    }
    const uint64_t values = static_cast<uint64_t>(static_cast<uint32_t>(nx)) *
                            static_cast<uint64_t>(static_cast<uint32_t>(ny)) *
                            static_cast<uint64_t>(kWireEmbd);
    if (values > std::numeric_limits<size_t>::max() || out.embd.size() != static_cast<size_t>(values)) {
        wire_fail("encoder returned incorrect embedding size");
    }
    for (const float v : out.embd) {
        if (!std::isfinite(v)) { wire_fail("encoder returned a non-finite embedding"); }
    }
}

void send_output(int fd, const vision_output & out, wire_time deadline, const wire_cancel_fn & cancel) {
    const uint64_t values = static_cast<uint64_t>(static_cast<uint32_t>(out.nx)) *
                            static_cast<uint64_t>(static_cast<uint32_t>(out.ny)) *
                            static_cast<uint64_t>(kWireEmbd);
    if (values > (std::numeric_limits<size_t>::max() - 16) / 4) { wire_fail("reply is too large"); }
    const size_t payload_bytes = static_cast<size_t>(values) * 4;
    std::vector<uint8_t> payload(payload_bytes);
    for (size_t i = 0; i < out.embd.size(); ++i) {
        uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(out.embd[i]), "float32 wire representation required");
        std::memcpy(&bits, &out.embd[i], sizeof(bits));
        put_le32(payload.data() + i * 4, bits);
    }
    std::array<uint8_t, 16> header{};
    std::memcpy(header.data(), "NVR1", 4);
    put_le32(header.data() + 4, static_cast<uint32_t>(out.nx));
    put_le32(header.data() + 8, static_cast<uint32_t>(out.ny));
    put_le32(header.data() + 12, static_cast<uint32_t>(out.n_embd));
    write_all(fd, header.data(), header.size(), deadline, cancel);
    write_all(fd, payload.data(), payload.size(), deadline, cancel);
}

vision_output receive_output(int fd, const rgb_image & image, wire_time deadline,
                             const wire_cancel_fn & cancel) {
    std::array<uint8_t, 16> header{};
    read_exact(fd, header.data(), header.size(), deadline, cancel);
    if (std::memcmp(header.data(), "NVR1", 4) != 0) { wire_fail("bad reply magic"); }
    const uint32_t nx = get_le32(header.data() + 4);
    const uint32_t ny = get_le32(header.data() + 8);
    const uint32_t n_embd = get_le32(header.data() + 12);
    const image_size target = wire_target(image);
    if (nx != static_cast<uint32_t>(target.width / kWireFactor) ||
        ny != static_cast<uint32_t>(target.height / kWireFactor) || n_embd != kWireEmbd) {
        wire_fail("reply has incompatible Nano dimensions");
    }
    const uint64_t values = static_cast<uint64_t>(nx) * static_cast<uint64_t>(ny) *
                            static_cast<uint64_t>(n_embd);
    if (values > (std::numeric_limits<size_t>::max() - 16) / 4) { wire_fail("reply is too large"); }
    const size_t payload_bytes = static_cast<size_t>(values) * 4;
    std::vector<uint8_t> payload(payload_bytes);
    read_exact(fd, payload.data(), payload.size(), deadline, cancel);
    check_no_trailing(fd);

    vision_output out;
    out.width   = target.width;
    out.height  = target.height;
    out.nx      = static_cast<int32_t>(nx);
    out.ny      = static_cast<int32_t>(ny);
    out.n_embd  = static_cast<int32_t>(n_embd);
    out.n_pos   = out.ny * (out.nx + 1);
    out.embd.resize(static_cast<size_t>(values));
    for (size_t i = 0; i < out.embd.size(); ++i) {
        const uint32_t bits = get_le32(payload.data() + i * 4);
        std::memcpy(&out.embd[i], &bits, sizeof(bits));
        if (!std::isfinite(out.embd[i])) { wire_fail("reply contains a non-finite embedding"); }
    }
    const int64_t rows = out.n_rows();
    out.pos.resize(static_cast<size_t>(rows) * 4);
    for (int64_t row = 0; row < rows; ++row) {
        const int32_t p = static_cast<int32_t>(row);
        out.pos[static_cast<size_t>(row * 4 + 0)] = p;
        out.pos[static_cast<size_t>(row * 4 + 1)] = p;
        out.pos[static_cast<size_t>(row * 4 + 2)] = p;
        out.pos[static_cast<size_t>(row * 4 + 3)] = 0;
    }
    return out;
}

vision_output wire_request_impl(const std::string & path, const rgb_image & image, const vision_hooks * hooks) {
    check_image(image);
    validate_existing_socket(path);
    const int fd = make_socket();
    fd_guard guard(fd);
    sockaddr_un addr = wire_address(path);
    const int r = ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
    const wire_time deadline = wire_clock::now() + kWireDeadline;
    wire_cancel_fn cancel = [hooks] { check_client_cancel(hooks); return false; };
    if (r != 0) {
        if (errno != EINPROGRESS && errno != EINTR) { wire_fail("AF_UNIX connect failed"); }
        wait_fd(fd, POLLOUT, deadline, cancel);
        int connect_error = 0;
        socklen_t len = sizeof(connect_error);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &connect_error, &len) != 0 || connect_error != 0) {
            wire_fail("AF_UNIX connect failed");
        }
    }
    require_peer_uid(fd);

    std::array<uint8_t, 12> header{};
    std::memcpy(header.data(), "NVS1", 4);
    put_le32(header.data() + 4, static_cast<uint32_t>(image.width));
    put_le32(header.data() + 8, static_cast<uint32_t>(image.height));
    write_all(fd, header.data(), header.size(), deadline, cancel);
    write_all(fd, image.rgb.data(), image.rgb.size(), deadline, cancel);
    if (::shutdown(fd, SHUT_WR) != 0) { wire_fail("cannot finish request"); }
    check_client_cancel(hooks);
    vision_output out = receive_output(fd, image, deadline, cancel);
    check_client_cancel(hooks);
    return out;
}

}  // namespace

struct vision_listener::impl {
    using encode_fn = std::function<vision_output(const rgb_image &, const vision_hooks *)>;
    struct pending_connection {
        int       fd;
        wire_time accepted;
    };

    std::string path_;
    encode_fn   encode_;
    int         listen_fd_ = -1;
    bool        have_owned_inode_ = false;
    dev_t       owned_dev_ = 0;
    ino_t       owned_ino_ = 0;

    std::atomic<bool> stopping_{false};
    std::deque<pending_connection> pending_;
    std::thread worker_thread_;

    impl(const std::string & path, encode_fn encode) : path_(path), encode_(std::move(encode)) {
        if (!encode_) { wire_fail("empty encoder callback"); }
        try {
            validate_parent(path_);
            struct stat st {};
            if (::lstat(path_.c_str(), &st) == 0) { wire_fail("refusing to replace an existing socket path"); }
            if (errno != ENOENT) { wire_fail("cannot inspect socket path"); }
            sockaddr_un addr = wire_address(path_);
            listen_fd_ = make_socket();
            if (::bind(listen_fd_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
                wire_fail("cannot bind AF_UNIX socket (existing paths are never unlinked)");
            }
            if (::lstat(path_.c_str(), &st) != 0 || !S_ISSOCK(st.st_mode) || st.st_uid != ::geteuid()) {
                wire_fail("cannot verify bound socket");
            }
            owned_dev_         = st.st_dev;
            owned_ino_         = st.st_ino;
            have_owned_inode_  = true;
            if (::fchmodat(AT_FDCWD, path_.c_str(), 0600, AT_SYMLINK_NOFOLLOW) != 0) {
                wire_fail("cannot set socket permissions");
            }
            if (::lstat(path_.c_str(), &st) != 0 || st.st_dev != owned_dev_ || st.st_ino != owned_ino_ ||
                !S_ISSOCK(st.st_mode) || (st.st_mode & 07777) != 0600) {
                wire_fail("bound socket permissions verification failed");
            }
            if (::listen(listen_fd_, 16) != 0) { wire_fail("cannot listen on AF_UNIX socket"); }
            worker_thread_ = std::thread([this] { worker_loop(); });
        } catch (...) {
            stopping_.store(true);
            if (worker_thread_.joinable()) { worker_thread_.join(); }
            if (listen_fd_ >= 0) { ::close(listen_fd_); listen_fd_ = -1; }
            drain_pending();
            unlink_owned();
            throw;
        }
    }

    ~impl() {
        stopping_.store(true);
        if (listen_fd_ >= 0) { ::shutdown(listen_fd_, SHUT_RDWR); }
        if (worker_thread_.joinable()) { worker_thread_.join(); }
        if (listen_fd_ >= 0) { ::close(listen_fd_); listen_fd_ = -1; }
        drain_pending();
        unlink_owned();
    }

    void drain_pending() {
        for (const pending_connection & p : pending_) {
            if (p.fd >= 0) { ::close(p.fd); }
        }
        pending_.clear();
    }

    void unlink_owned() {
        if (!have_owned_inode_) { return; }
        struct stat st {};
        if (::lstat(path_.c_str(), &st) == 0 && S_ISSOCK(st.st_mode) && st.st_dev == owned_dev_ &&
            st.st_ino == owned_ino_) {
            ::unlink(path_.c_str());
        }
        have_owned_inode_ = false;
    }

    // Accept at most the bounded queue's capacity.  The same joined worker
    // accepts and encodes; while an encoder is running, the kernel listen
    // backlog (16) is the only additional pending-connection storage.
    bool accept_one(bool wait) {
        if (stopping_.load(std::memory_order_acquire) || pending_.size() >= kWireQueueCapacity) { return false; }
        pollfd pfd{};
        pfd.fd      = listen_fd_;
        pfd.events  = POLLIN;
        pfd.revents = 0;
        const int pr = ::poll(&pfd, 1, wait ? kWirePollSliceMs : 0);
        if (pr < 0) { return false; }
        if (pr == 0 || !(pfd.revents & POLLIN)) { return false; }
        const int fd = ::accept(listen_fd_, nullptr, nullptr);
        if (fd < 0) { return false; }
        fd_guard guard(fd);
        try {
            set_nonblocking(fd);
            if (!peer_same_uid(fd)) { wire_fail("peer is not the effective user"); }
        } catch (...) {
            return false;
        }
        if (stopping_.load(std::memory_order_relaxed) || pending_.size() >= kWireQueueCapacity) { return false; }
        pending_.push_back(pending_connection{fd, wire_clock::now()});
        guard.release();
        return true;
    }

    void process_connection(int fd, wire_time accepted) {
        fd_guard guard(fd);
        require_peer_uid(fd);
        const wire_time deadline = accepted + kWireDeadline;
        wire_cancel_fn io_cancel = [this, deadline] {
            return stopping_.load(std::memory_order_acquire) || wire_clock::now() >= deadline;
        };
        std::array<uint8_t, 12> header{};
        read_exact(fd, header.data(), header.size(), deadline, io_cancel);
        if (std::memcmp(header.data(), "NVS1", 4) != 0) { wire_fail("bad request magic"); }
        const uint32_t w = get_le32(header.data() + 4);
        const uint32_t h = get_le32(header.data() + 8);
        if (w == 0 || h == 0 || w > static_cast<uint32_t>(kWireMaxSide) ||
            h > static_cast<uint32_t>(kWireMaxSide)) {
            wire_fail("invalid original dimensions");
        }
        const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
        if (pixels > kWireMaxPixels) { wire_fail("original image is too large"); }
        const uint64_t rgb_bytes = pixels * UINT64_C(3);
        if (rgb_bytes > std::numeric_limits<size_t>::max()) { wire_fail("request is too large"); }

        rgb_image image;
        image.width  = static_cast<int32_t>(w);
        image.height = static_cast<int32_t>(h);
        image.rgb.resize(static_cast<size_t>(rgb_bytes));
        read_exact(fd, image.rgb.data(), image.rgb.size(), deadline, io_cancel);
        check_no_trailing(fd);
        if (peer_disconnected(fd)) { throw vision_cancelled(); }

        vision_hooks hooks;
        hooks.cancel = [this, fd, deadline] {
            return stopping_.load(std::memory_order_acquire) || peer_disconnected(fd) || wire_clock::now() >= deadline;
        };
        vision_output out = encode_(image, &hooks);
        if (stopping_.load(std::memory_order_acquire) || peer_disconnected(fd) || wire_clock::now() >= deadline) {
            throw vision_cancelled();
        }
        validate_output(image, out);
        send_output(fd, out, deadline, hooks.cancel);
    }

    void worker_loop() {
        try {
            while (!stopping_.load(std::memory_order_acquire)) {
                // Fill the bounded queue from already-pending connections,
                // then encode exactly one request before accepting more.
                while (!stopping_.load(std::memory_order_acquire) && pending_.size() < kWireQueueCapacity &&
                       accept_one(false)) {
                }
                if (pending_.empty()) {
                    if (stopping_.load(std::memory_order_acquire)) { break; }
                    (void) accept_one(true);
                    continue;
                }
                const pending_connection p = pending_.front();
                pending_.pop_front();
                try {
                    process_connection(p.fd, p.accepted);
                } catch (...) {
                    // Protocol and encoder errors are represented by closing
                    // this connection; no error text or image data is sent.
                }
            }
        } catch (...) {
            stopping_.store(true, std::memory_order_release);
        }
    }
};

vision_listener::vision_listener(const std::string & path,
                                 std::function<vision_output(const rgb_image &, const vision_hooks *)> encode)
    : p_(new impl(path, std::move(encode))) {}
vision_listener::~vision_listener() = default;

vision_output vision_request(const std::string & path, const rgb_image & image, const vision_hooks * hooks) {
    return wire_request_impl(path, image, hooks);
}

#else  // Other operating systems fail closed; there is no fallback transport.

}  // namespace

struct vision_listener::impl {
    impl(const std::string &, std::function<vision_output(const rgb_image &, const vision_hooks *)>) {
        throw error("vision wire: AF_UNIX transport is only supported on Linux");
    }
};

vision_listener::vision_listener(const std::string & path,
                                 std::function<vision_output(const rgb_image &, const vision_hooks *)> encode)
    : p_(new impl(path, std::move(encode))) {}
vision_listener::~vision_listener() = default;

vision_output vision_request(const std::string &, const rgb_image &, const vision_hooks *) {
    throw error("vision wire: AF_UNIX transport is only supported on Linux");
}

#endif

}  // namespace nc
