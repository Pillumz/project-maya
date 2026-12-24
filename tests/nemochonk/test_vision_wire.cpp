// Project Maya - nemochonk
// Offline NVS1/NVR1 transport tests.  No model, GPU, service, or network is used.
#include "nc_vision_wire.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

void check(bool condition, const char * message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++g_failures;
    }
}

nc::rgb_image make_image(int32_t width, int32_t height, uint8_t seed) {
    nc::rgb_image image;
    image.width  = width;
    image.height = height;
    image.rgb.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
    for (size_t i = 0; i < image.rgb.size(); ++i) { image.rgb[i] = static_cast<uint8_t>(seed + i * 17); }
    return image;
}

nc::vision_output fake_encode(const nc::rgb_image & image, const nc::vision_hooks *) {
    const nc::image_size target = nc::vision_target_size(image.width, image.height, 28, 1540);
    nc::vision_output out;
    out.width   = target.width;
    out.height  = target.height;
    out.nx      = target.width / 28;
    out.ny      = target.height / 28;
    out.n_embd  = 3072;
    out.n_pos   = out.ny * (out.nx + 1);
    out.embd.resize(static_cast<size_t>(out.nx) * static_cast<size_t>(out.ny) * 3072);
    const uint8_t seed = image.rgb.empty() ? 0 : image.rgb[0];
    for (size_t i = 0; i < out.embd.size(); ++i) {
        out.embd[i] = static_cast<float>(static_cast<int>(seed) + static_cast<int>(i % 31)) / 100.0f;
    }
    // pos and n_pos are intentionally not needed by the wire protocol.
    out.pos.clear();
    out.n_pos = 0;
    return out;
}

#if defined(__linux__)

struct temp_dir {
    std::string path;
    temp_dir() {
        char name[] = "/tmp/nc-vision-wire-XXXXXX";
        char * p = ::mkdtemp(name);
        if (!p) { throw std::runtime_error("mkdtemp failed"); }
        path = p;
        ::chmod(path.c_str(), 0700);
    }
    ~temp_dir() {
        // Tests remove any replacement files they deliberately create.
        ::rmdir(path.c_str());
    }
};

void put32(std::vector<uint8_t> & out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value));
    out.push_back(static_cast<uint8_t>(value >> 8));
    out.push_back(static_cast<uint8_t>(value >> 16));
    out.push_back(static_cast<uint8_t>(value >> 24));
}

uint32_t get32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

int raw_connect(const std::string & path) {
    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { return -1; }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool write_some(int fd, const uint8_t * data, size_t bytes) {
    size_t off = 0;
    while (off < bytes) {
        const ssize_t n = ::send(fd, data + off, std::min<size_t>(bytes - off, 3), MSG_NOSIGNAL);
        if (n <= 0) { return false; }
        off += static_cast<size_t>(n);
    }
    return true;
}

std::vector<uint8_t> request_bytes(const nc::rgb_image & image) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'N', 'V', 'S', '1'});
    put32(out, static_cast<uint32_t>(image.width));
    put32(out, static_cast<uint32_t>(image.height));
    out.insert(out.end(), image.rgb.begin(), image.rgb.end());
    return out;
}

std::vector<uint8_t> read_all(int fd) {
    std::vector<uint8_t> out;
    uint8_t buffer[97];
    for (;;) {
        const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
        if (n > 0) {
            out.insert(out.end(), buffer, buffer + n);
            continue;
        }
        if (n < 0 && errno == EINTR) { continue; }
        break;
    }
    return out;
}

void test_independent_and_framing() {
    temp_dir dir;
    const std::string path = dir.path + "/vision.sock";
    std::atomic<int> calls{0};
    std::atomic<int> active{0};
    std::atomic<int> max_active{0};
    nc::vision_listener listener(path, [&](const nc::rgb_image & image, const nc::vision_hooks * hooks) {
        ++calls;
        const int now = ++active;
        int old = max_active.load();
        while (now > old && !max_active.compare_exchange_weak(old, now)) {}
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        nc::vision_output out = fake_encode(image, hooks);
        --active;
        return out;
    });

    struct stat st {};
    check(::lstat(path.c_str(), &st) == 0 && S_ISSOCK(st.st_mode), "listener creates a socket");
    check((st.st_mode & 07777) == 0600, "listener socket is mode 0600");

    const nc::rgb_image first = make_image(31, 17, 4);
    const nc::rgb_image second = make_image(7, 9, 91);
    const nc::vision_output a = nc::vision_request(path, first, nullptr);
    const nc::vision_output b = nc::vision_request(path, second, nullptr);
    const nc::image_size ta = nc::vision_target_size(first.width, first.height, 28, 1540);
    const nc::image_size tb = nc::vision_target_size(second.width, second.height, 28, 1540);
    check(a.width == ta.width && a.height == ta.height && a.nx == ta.width / 28 && a.ny == ta.height / 28,
          "first request reconstructs target metadata");
    check(b.width == tb.width && b.height == tb.height && b.nx == tb.width / 28 && b.ny == tb.height / 28,
          "second request is independent");
    check(a.n_embd == 3072 && b.n_embd == 3072, "fixed embedding dimension");
    check(a.n_pos == a.ny * (a.nx + 1) && a.pos.size() == static_cast<size_t>(a.n_rows()) * 4,
          "client reconstructs positions");
    check(a.embd.size() == static_cast<size_t>(a.n_rows()) * 3072 &&
              b.embd.size() == static_cast<size_t>(b.n_rows()) * 3072,
          "embedding sizes are exact");
    check(calls.load() == 2, "two independent callbacks");

    // A raw client writes and reads in tiny pieces, exercising partial I/O and
    // the exact external framing rather than only the convenience client.
    const int fd = raw_connect(path);
    check(fd >= 0, "raw framing client connects");
    if (fd >= 0) {
        const std::vector<uint8_t> request = request_bytes(first);
        check(write_some(fd, request.data(), request.size()), "raw fragmented request write");
        ::shutdown(fd, SHUT_WR);
        const std::vector<uint8_t> reply = read_all(fd);
        ::close(fd);
        check(reply.size() >= 16 && std::memcmp(reply.data(), "NVR1", 4) == 0, "raw reply magic");
        if (reply.size() >= 16) {
            check(get32(reply.data() + 4) == static_cast<uint32_t>(a.nx) &&
                      get32(reply.data() + 8) == static_cast<uint32_t>(a.ny) &&
                      get32(reply.data() + 12) == 3072,
                  "raw reply dimensions");
            check(reply.size() == 16 + static_cast<size_t>(a.n_rows()) * 3072 * 4,
                  "raw reply has exact payload size");
        }
    }

    // Several callers share the one encoding worker; the queue remains bounded
    // and callbacks never run concurrently.
    std::vector<std::thread> callers;
    for (int i = 0; i < 3; ++i) {
        callers.emplace_back([&, i] {
            try {
                (void) nc::vision_request(path, i & 1 ? first : second, nullptr);
            } catch (...) {
                check(false, "concurrent request failed");
            }
        });
    }
    for (std::thread & t : callers) { t.join(); }
    check(max_active.load() == 1, "single encoding worker");
    check(calls.load() == 6, "all independent requests reached the callback");
}

void test_bad_dimensions_and_output() {
    temp_dir dir;
    const std::string path = dir.path + "/vision.sock";
    std::atomic<int> calls{0};
    nc::vision_listener listener(path, [&](const nc::rgb_image & image, const nc::vision_hooks * hooks) {
        ++calls;
        return fake_encode(image, hooks);
    });

    bool threw = false;
    try {
        (void) nc::vision_request(path, nc::rgb_image{}, nullptr);
    } catch (const nc::error &) {
        threw = true;
    }
    check(threw && calls.load() == 0, "zero dimensions fail before allocation or callback");

    nc::rgb_image too_wide = make_image(1, 1, 1);
    too_wide.width = 16385;
    threw = false;
    try {
        (void) nc::vision_request(path, too_wide, nullptr);
    } catch (const nc::error &) {
        threw = true;
    }
    check(threw && calls.load() == 0, "oversize dimensions fail before callback");

    const int fd = raw_connect(path);
    check(fd >= 0, "bad-dimension raw client connects");
    if (fd >= 0) {
        std::vector<uint8_t> bad = {'N', 'V', 'S', '1'};
        put32(bad, 0);
        put32(bad, 1);
        check(write_some(fd, bad.data(), bad.size()), "bad-dimension request write");
        ::shutdown(fd, SHUT_WR);
        const std::vector<uint8_t> reply = read_all(fd);
        ::close(fd);
        check(reply.empty(), "bad dimensions close without an error reply");
        check(calls.load() == 0, "bad dimensions never reach encoder");
    }

    // Extra request bytes are not silently ignored as another frame.
    const int trailing_fd = raw_connect(path);
    check(trailing_fd >= 0, "trailing-data raw client connects");
    if (trailing_fd >= 0) {
        std::vector<uint8_t> trailing = request_bytes(make_image(2, 2, 7));
        trailing.push_back(0);
        check(write_some(trailing_fd, trailing.data(), trailing.size()), "trailing-data request write");
        ::shutdown(trailing_fd, SHUT_WR);
        const std::vector<uint8_t> reply = read_all(trailing_fd);
        ::close(trailing_fd);
        check(reply.empty() && calls.load() == 0, "trailing request data closes before encoding");
    }

    // A valid request with a wrong callback embedding size is also a close, not
    // a truncated or fallback response.
    // Use a separate listener with a callback which knows the actual image.
    nc::vision_listener wrong_listener(dir.path + "/wrong-output.sock",
                                       [](const nc::rgb_image & image, const nc::vision_hooks * hooks) {
                                           nc::vision_output out = fake_encode(image, hooks);
                                           out.embd.pop_back();
                                           return out;
                                       });
    threw = false;
    try {
        (void) nc::vision_request(dir.path + "/wrong-output.sock", make_image(2, 2, 7), nullptr);
    } catch (const nc::error &) {
        threw = true;
    }
    check(threw, "wrong embedding size is rejected");

    nc::vision_listener nonfinite_listener(dir.path + "/nonfinite-output.sock",
                                           [](const nc::rgb_image & image, const nc::vision_hooks * hooks) {
                                               nc::vision_output out = fake_encode(image, hooks);
                                               out.embd[0] = std::numeric_limits<float>::quiet_NaN();
                                               return out;
                                           });
    threw = false;
    try {
        (void) nc::vision_request(dir.path + "/nonfinite-output.sock", make_image(2, 2, 7), nullptr);
    } catch (const nc::error &) {
        threw = true;
    }
    check(threw, "non-finite embedding is rejected");
}

void test_cancellation_and_teardown() {
    temp_dir dir;
    const std::string path = dir.path + "/vision.sock";
    std::atomic<bool> entered{false};
    std::atomic<bool> finished{false};
    nc::vision_listener listener(path, [&](const nc::rgb_image &, const nc::vision_hooks * hooks) -> nc::vision_output {
        entered.store(true);
        while (!hooks->cancel()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        finished.store(true);
        throw nc::vision_cancelled();
    });

    nc::vision_hooks hooks;
    hooks.cancel = [] { return true; };
    bool cancelled = false;
    try {
        (void) nc::vision_request(path, make_image(2, 2, 3), &hooks);
    } catch (const nc::vision_cancelled &) {
        cancelled = true;
    }
    check(cancelled && !entered.load(), "client STOP cancels before connecting work");

    const int fd = raw_connect(path);
    check(fd >= 0, "disconnect client connects");
    if (fd >= 0) {
        const nc::rgb_image image = make_image(2, 2, 3);
        const std::vector<uint8_t> request = request_bytes(image);
        check(write_some(fd, request.data(), request.size()), "disconnect request write");
        ::shutdown(fd, SHUT_WR);
        for (int i = 0; i < 2000 && !entered.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(entered.load(), "encoder entered before disconnect");
        ::close(fd);  // full close, unlike the request's SHUT_WR half-close
        for (int i = 0; i < 2000 && !finished.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(finished.load(), "peer disconnect cancels encoder through hooks");
    }

    // Cancelling the convenience client also closes its socket and propagates
    // the disconnect to the server-side cancellation hook.
    entered.store(false);
    finished.store(false);
    std::atomic<bool> client_stop{false};
    std::atomic<bool> client_cancelled{false};
    nc::vision_hooks dynamic_hooks;
    dynamic_hooks.cancel = [&] { return client_stop.load(); };
    std::thread dynamic_request([&] {
        try {
            (void) nc::vision_request(path, make_image(2, 2, 5), &dynamic_hooks);
        } catch (const nc::vision_cancelled &) {
            client_cancelled.store(true);
        } catch (...) {
            check(false, "dynamic client cancellation returned the wrong error");
        }
    });
    for (int i = 0; i < 2000 && !entered.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(entered.load(), "dynamic client encoder entered");
    client_stop.store(true);
    dynamic_request.join();
    for (int i = 0; i < 2000 && !finished.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(client_cancelled.load() && finished.load(), "client STOP propagates through disconnect hooks");

    // STOP wakes a cooperative encoder and the destructor joins the worker.
    std::atomic<bool> stop_entered{false};
    std::atomic<bool> stop_finished{false};
    const std::string stop_path = dir.path + "/stop.sock";
    auto stop_listener = std::make_unique<nc::vision_listener>(stop_path,
        [&](const nc::rgb_image &, const nc::vision_hooks * hooks) -> nc::vision_output {
            stop_entered.store(true);
            while (!hooks->cancel()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
            stop_finished.store(true);
            throw nc::vision_cancelled();
        });
    const int stop_fd = raw_connect(stop_path);
    check(stop_fd >= 0, "STOP client connects");
    if (stop_fd >= 0) {
        const nc::rgb_image image = make_image(2, 2, 8);
        const std::vector<uint8_t> request = request_bytes(image);
        check(write_some(stop_fd, request.data(), request.size()), "STOP request write");
        ::shutdown(stop_fd, SHUT_WR);
        for (int i = 0; i < 2000 && !stop_entered.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(stop_entered.load(), "STOP encoder entered");
        stop_listener.reset();
        check(stop_finished.load(), "STOP cancels and joins encoder");
        struct stat st {};
        check(::lstat(stop_path.c_str(), &st) != 0, "listener removes only its owned socket");
        ::close(stop_fd);
    }
}

void test_path_safety() {
    temp_dir dir;
    const std::string path = dir.path + "/vision.sock";
    {
        std::ofstream marker(path, std::ios::binary);
        marker << "keep";
    }
    bool threw = false;
    try {
        nc::vision_listener listener(path, fake_encode);
    } catch (const nc::error &) {
        threw = true;
    }
    check(threw, "existing path is not overwritten");
    struct stat st {};
    check(::lstat(path.c_str(), &st) == 0 && !S_ISSOCK(st.st_mode), "existing non-socket remains untouched");
    ::unlink(path.c_str());

    threw = false;
    try {
        nc::vision_listener listener("relative.sock", fake_encode);
    } catch (const nc::error &) {
        threw = true;
    }
    check(threw, "relative socket path fails closed");

    const std::string public_dir = dir.path + "/public";
    check(::mkdir(public_dir.c_str(), 0755) == 0, "create public test directory");
    ::chmod(public_dir.c_str(), 0755);
    threw = false;
    try {
        nc::vision_listener listener(public_dir + "/vision.sock", fake_encode);
    } catch (const nc::error &) {
        threw = true;
    }
    check(threw, "non-private parent directory fails closed");
    ::rmdir(public_dir.c_str());
}

#endif

}  // namespace

int main() {
#if defined(__linux__)
    test_independent_and_framing();
    test_bad_dimensions_and_output();
    test_cancellation_and_teardown();
    test_path_safety();
#else
    bool threw = false;
    try {
        (void) nc::vision_request("unused", nc::rgb_image{}, nullptr);
    } catch (const nc::error &) {
        threw = true;
    }
    check(threw, "non-Linux transport fails closed");
#endif
    if (g_failures != 0) {
        std::cerr << g_failures << " vision wire test(s) failed\n";
        return 1;
    }
    std::cout << "vision wire tests passed\n";
    return 0;
}
