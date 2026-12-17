#include "../src/ds4/ds4_ssd_tier.hpp"
#include <cstdio>

using namespace maya::ds4;

#define CHECK(test) do { if (!(test)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #test); return 1; } } while (0)

int main() {
    CHECK(ssd_tier_limit(0) == 0 && ssd_tier_limit(4) == 0);
    CHECK(ssd_tier_limit(1) == (2ull << 30) && ssd_tier_limit(2) == (2ull << 30));
    CHECK(ssd_tier_limit(3) == (4ull << 30));
    CHECK(ssd_tier_limit(1, "4096") == (4ull << 30) && ssd_tier_limit(2, "3072") == (3ull << 30));
    CHECK(!ssd_tier_limit(0, "1") && ssd_tier_limit(3, "1") == (1ull << 20));
    CHECK(ssd_tier_limit(1, "6144") == (6ull << 30) && ssd_tier_limit(2, "5120") == (5ull << 30));
    CHECK(ssd_tier_limit(1, "10240") == (10ull << 30) && ssd_tier_limit(2, "6144") == (6ull << 30));
    CHECK(!ssd_tier_limit(3, "4097") && !ssd_tier_limit(2, "6145"));
    for (const char* bad : {"", "no", "0", "1.2", " 4", "-3", "10241", "99999999999999999999"})
        CHECK(!ssd_tier_limit(1, bad));
    for (int bits = 0; bits < 32; ++bits) {
        CHECK(ssd_tier_allowed(2, bits & 1, bits & 2, bits & 4, bits & 8, bits & 16) == (bits == 2));
    }
    CHECK(!ssd_tier_allowed(0, false, true, false, false, false));
    struct Layout {
        int n_exp = 4, mx_file[3] = {0, 1, 2};
        uint64_t mx_off[3] = {9, 10, 11}, mx_stride[3] = {8, 16, 24};
    } layout;
    std::array<size_t, 4> off{0, 4, 8, 16};
    uint8_t buf[16]{};
    for (int fail = 0; fail <= 3; ++fail) {
        int calls = 0;
        auto read = [&](int f, uint64_t pos, size_t n, uint8_t* dst) {
            if (f != calls++ || pos != (uint64_t) (25 + 17 * f) || n != (size_t) f + 2 || dst != buf + off[f])
                return false;
            return f != fail;
        };
        CHECK(ssd_read(layout, 2, buf, off, [](int i) { return i + 2; }, read) == (fail == 3));
        CHECK(calls == std::min(3, fail + 1));
        CHECK(!ssd_read(layout, 4, buf, off, [](int) { return 1; }, read));
        CHECK(!ssd_read(layout, 2, buf, off, [](int) { return 5; }, read));
        CHECK(calls == std::min(3, fail + 1));
    }
    std::string mask = "RSRR";   // 'R' means resident: GPU or RAM
    std::vector<int> gpu{0, -1, -1, -1}, ram{-1, -1, 0, 1};
    int spare = 2;
    std::vector<float> prior{0, 0, 2, 1};
    std::vector<uint32_t> counters{9, 9, 9, 9, 1, 50000, 5, 8};
    SsdHistory policy;
    policy.reset(counters);
    auto observe = [&](bool prompt, int free) {
        SsdChoice c;
        policy.observe(1, 4, counters, prompt, mask, ram, prior, free, c);
        return c.move;
    };
    CHECK(!policy.tick(7, false) && policy.tick(1, false));
    CHECK(observe(false, spare).layer == -1);   // seed profile alone never causes I/O
    ++counters[5];
    CHECK(policy.tick(8, false) && observe(false, spare).layer == -1);   // one miss
    ++counters[5];
    CHECK(policy.tick(8, false) && observe(false, -1).layer == -1);   // GPU transfer has the spare
    CHECK(policy.tick(8, false) && observe(false, spare).layer == -1);   // no new demand
    ++counters[5];
    CHECK(policy.tick(8, false));
    SsdMove m = observe(false, spare);
    CHECK(m.layer == 1 && m.in == 1 && m.out == 3 && m.seen == 8 && m.slot == spare && m.victim == 1);
    SsdReservation lease;
    CHECK(!lease.reserve(m, true) && !lease.busy());
    CHECK(lease.reserve(m, false) && lease.owns(1) && !lease.owns(2));
    SsdMove previous = m;
    CHECK(!lease.reserve(m, false) && lease.matches(previous));
    lease.release();
    CHECK(!lease.matches(previous));
    CHECK(lease.reserve(m, false) && !lease.matches(previous) && lease.matches(m));
    CHECK(ssd_move_ok(m, mask, gpu, ram, spare, 3));
    CHECK(!ssd_move_ok(m, mask, gpu, {-1, -1, 2, 1}, spare, 3));
    CHECK(!ssd_move_ok(m, mask, gpu, {-1, -1, 1, 1}, spare, 3));
    CHECK(!ssd_move_ok(m, mask, gpu, ram, 1, 3));
    CHECK(!ssd_move_ok(m, mask, gpu, ram, 2, 2));
    CHECK(!ssd_move_ok(m, "RRRR", gpu, ram, spare, 3));
    CHECK(!ssd_move_ok(m, mask, {0, 1, -1, -1}, ram, spare, 3));
    CHECK(!ssd_move_ok(m, mask, gpu, {-1, -1, 1, 0}, spare, 3));
    SsdMove invalid = m;
    invalid.in = -1;
    CHECK(!ssd_move_ok(invalid, mask, gpu, ram, spare, 3));
    invalid = m;
    invalid.victim = spare;
    CHECK(!ssd_move_ok(invalid, mask, gpu, {-1, -1, 0, 2}, spare, 3));
    auto publish = [&](bool complete, uint32_t seen) {
        return ssd_publish(m, complete, seen, mask, gpu, ram, spare, 3);
    };
    CHECK(!publish(false, 8));   // partial read
    CHECK(!publish(true, 9));    // victim back in demand
    CHECK(mask == "RSRR" && spare == 2 && ram[1] == -1 && ram[3] == 1);
    CHECK(publish(true, 8));
    lease.release();
    CHECK(mask == "RRRS" && spare == 1 && ram[1] == 2 && ram[3] == -1);
    CHECK(!publish(true, 8));   // stale result cannot be used twice

    // No single bulk input, however repetitive, can displace a resident by itself.
    counters[7] += 90000;
    CHECK(policy.tick(90000, true) && observe(true, spare).layer == -1);
    counters[7] += 100;
    CHECK(policy.tick(6000, true));
    m = observe(true, spare);
    CHECK(m.in == 3 && m.out == 2 && publish(true, counters[6]));
    CHECK(mask == "RRSR" && spare == 0 && ram[2] == -1 && ram[3] == 1);

    // Rotate one SSD place a thousand times; every other ID has exactly one
    // owner and neither live copy ever aliases the spare.
    int rotations = 0;
    for (int i = 0; i < 1000; ++i) {
        const int in = (int) mask.find('S');
        counters[4 + in] += 8;
        CHECK(policy.tick(256, true));
        observe(true, -1);
        CHECK(policy.tick(8, false));
        counters[4 + in] += 8;
        m = observe(false, spare);
        if (m.layer != -1) {
            CHECK(lease.reserve(m, false) && lease.matches(m));
            CHECK(publish(true, m.seen));
            lease.release();
            ++rotations;
        }
        CHECK(std::count(mask.begin(), mask.end(), 'S') == 1);
        int seen[3]{};
        ++seen[spare];
        for (int j = 0; j < 4; ++j) {
            CHECK((mask[j] == 'S') + (gpu[j] >= 0) + (ram[j] >= 0) == 1);
            if (ram[j] >= 0) ++seen[ram[j]];
        }
        CHECK(seen[0] == 1 && seen[1] == 1 && seen[2] == 1);
    }
    CHECK(rotations > 500);
    return 0;
}
