// Invoked by ds4_engram_remote_test.py against an isolated synthetic table, without CUDA.
#include "../src/ds4/ds4_engram_remote.hpp"
#include <array>
#include <cstdlib>
#include <cstdio>

using namespace maya::ds4;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (0)

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const int port = std::atoi(argv[1]);
    constexpr int stride = 176, size = stride * 991;
    constexpr uint64_t base = 192;
    EgReader reader;
    reader.remote_rows = [port](EgBatch& b, int first, int last) {
        return remote_eg_rows(port, 6, base, size, stride, b, first, last);
    };
    reader.start({}, 4);
    EgBatch b;
    std::vector<std::array<uint8_t, stride>> dst(5000);
    for (int n : {1, 5000, 17}) {
        b.clear();
        for (int i = 0; i < n; ++i) {
            EgRead r;
            r.file = 6;
            r.off = base + (uint64_t) ((i * 123 + n) % 991) * stride;
            r.n = stride;
            r.dst = dst[(size_t) i].data();
            b.reads.push_back(r);
        }
        reader.submit_zones(b, 4096);
        reader.wait(b);
        for (int i = 0; i < n; ++i) {
            CHECK(b.ok[(size_t) i] == 1);
            for (int j = 0; j < stride; ++j)
                CHECK(dst[(size_t) i][(size_t) j] == (b.reads[(size_t) i].off + j) % 251);
        }
    }
    reader.stop();
    b.reads[0].off = base + size;
    CHECK(!remote_eg_rows(port, 6, base, size, stride, b, 0, 1));
    // Even if a client claims a larger table the server must refuse the range.
    CHECK(!remote_eg_rows(port, 6, base, size + stride, stride, b, 0, 1));
    std::puts("remote Engram rows OK");
}
