// Batched read-only Engram lookups on the host holding the table. One TCP stream per reader.
#pragma once
#include "ds4_engram_io.hpp"
#include "ds4_part_net.hpp"

namespace maya::ds4 {
// The caller checks both machines' GGUF hashes before connecting. Offsets are absolute in the table shard.
// Only self-contained rows are supported; uncompressed rows with separate scales need another protocol.
inline bool remote_eg_rows(int port, int file, uint64_t base, uint64_t bytes, uint32_t stride,
                           EgBatch& b, int begin, int end) {
    if (!stride || stride > 4096 || bytes < stride || begin < 0 || end <= begin || end - begin > 512 ||
        (size_t) end > b.reads.size()) return false;
    constexpr uint32_t op = 0x3147454d; // MEG1, same native little-endian framing as the pool
    part::Writer req;
    req.put<uint32_t>(stride);
    for (int i = begin; i < end; ++i) {
        const EgRead& r = b.reads[(size_t) i];
        if (r.file != file || r.mx8 || r.n2 || r.n != stride || !r.dst || r.off < base ||
            r.off - base > bytes - stride || (r.off - base) % stride) return false;
        req.put<uint64_t>(r.off);
    }
    thread_local part::Conn conn;
    thread_local int peer = -1;
    if (conn.ok() && peer != port) conn.close();
    if (!conn.ok()) {
        std::string why;
        if (!conn.connect("127.0.0.1", port, 5000, why)) return false;
        peer = port;
        conn.set_timeout(30000);
    }
    const size_t size = (size_t) (end - begin) * stride;
    thread_local std::vector<uint8_t> reply;
    uint32_t code = 0;
    if (!conn.send_frame(op, req.b.data(), req.b.size()) || !conn.recv_frame(code, reply, size) ||
        code != op || reply.size() != size) {
        conn.close();
        return false;
    }
    for (int i = begin; i < end; ++i)
        std::memcpy(b.reads[(size_t) i].dst, reply.data() + (size_t) (i - begin) * stride, stride);
    return true;
}
} // namespace maya::ds4
