// tests/ds4_strict_resident_test.cpp - MAYA_DS4_STRICT_RESIDENT's rules (src/ds4/ds4_strict_resident.hpp), each
// against the cases ds4_model.cu meets them with.  CPU only, no model, no GPU.
#include "../src/ds4/ds4_strict_resident.hpp"

#include <cstdio>
#include <cstring>
#include <sstream>

namespace d = maya::ds4;

static int fails = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++fails;                                                   \
        }                                                              \
    } while (0)

// the settings the strict run asks for: GGUF, DS4_REQUIRE_ALL_RAM=1, --mmap-experts off, --no-expert-cache,
// no RAM store, no copy swap, no RAM tier, pinning on
static d::StrictResidentConfig good() {
    d::StrictResidentConfig c;
    c.gguf = true;
    c.require_all_ram = true;
    c.mmap_experts = 0;
    c.expert_cache = false;
    return c;
}

int main() {
    {
        std::vector<std::string> masks;
        std::istringstream ok("14 GRRG\n15 RGGG\n");
        CHECK(d::read_placement(ok, 14, 16, 4, masks));
        CHECK(masks.size() == 16 && masks[14] == "GRRG" && masks[15] == "RGGG");
        for (const char* bad : {"", "14 GRRG\n", "15 RGGG\n14 GRRG\n", "14 GRRG\n14 RGGG\n",
                                "14 GRR?\n15 RGGG\n", "14 GRG\n15 RGGG\n", "14 GRRG\n15 RGGG\n16 GRGG\n"}) {
            std::istringstream in(bad);
            CHECK(!d::read_placement(in, 14, 16, 4, masks));
        }
    }
    {
        CHECK(d::cold_stage_ok(3, false, true, false));
        CHECK(!d::cold_stage_ok(2, false, true, false));
        CHECK(!d::cold_stage_ok(3, true, true, false));
        CHECK(!d::cold_stage_ok(3, false, false, false));
        CHECK(!d::cold_stage_ok(3, false, true, true));
        d::ColdBudget b;
        CHECK(b.limit == (4ull << 30));
        CHECK(!b.add(1024, true) && !b.add(0, false));
        CHECK(b.add(b.limit - 1, false) && b.add(1, false));
        CHECK(!b.add(1, false) && b.count == 2 && b.bytes == b.limit);
        d::ColdBudget larger{6ull << 30};
        CHECK(larger.add(5ull << 30, false) && !larger.add((1ull << 30) + 1, false));
        CHECK(larger.add(1ull << 30, false) && !larger.add(1, false));
        CHECK(!b.add(1, false));
        std::vector<std::string> masks;
        std::istringstream valid("24 SRRS\n25 RRRR\n"), invalid("24 GRRS\n25 RRRR\n"), strict("24 SRRS\n25 RRRR\n");
        CHECK(d::read_placement(valid, 24, 26, 4, masks, true) && masks[24] == "SRRS");
        CHECK(!d::read_placement(invalid, 24, 26, 4, masks, true));
        CHECK(!d::read_placement(strict, 24, 26, 4, masks));
    }
    {   // the switch itself: unset / empty off, else its value != 0
        CHECK(!d::strict_resident_on(nullptr));
        CHECK(!d::strict_resident_on(""));
        CHECK(!d::strict_resident_on("0"));
        CHECK(d::strict_resident_on("1"));
        CHECK(d::strict_resident_on("2"));
    }
    {   // the asked-for settings pass
        std::string why;
        CHECK(d::strict_resident_config_ok(good(), why));
        CHECK(why.empty());
    }
    {
        auto c = good();
        std::string why;
        c.adapt = true;
        CHECK(!d::strict_resident_config_ok(c, why));
        c.expert_cache = true;
        CHECK(d::strict_resident_config_ok(c, why));
        c.require_all_ram = false;
        CHECK(!d::strict_resident_config_ok(c, why));
        CHECK(d::resident_plan_slots(0, 384, true) == 0);
        CHECK(d::resident_plan_slots(31, 384, true) == 32);
        CHECK(d::resident_plan_slots(383, 384, true) == -1);
        CHECK(d::resident_plan_slots(384, 384, true) == 384);
        CHECK(d::resident_plan_slots(383, 384, false) == 383);
        CHECK(d::resident_exchange_ok(-1, 3, 2, -1, 0, 4, 3, 5));
        CHECK(!d::resident_exchange_ok(-1, 3, 2, -1, 2, 4, 3, 5));
        CHECK(!d::resident_exchange_ok(-1, 3, 2, -1, 0, 3, 3, 5));
        CHECK(!d::resident_exchange_ok(-1, 3, 2, -1, 0, -1, 3, 5));
        CHECK(!d::resident_exchange_ok(-1, 3, 2, -1, 0, 5, 3, 5));
        CHECK(!d::resident_exchange_ok(-1, -1, 2, -1, 0, 4, 3, 5));
        for (int fault = 0; fault <= 7; ++fault) {
            int calls = 0, fences = 0;
            int v[2][3] = {{1, 2, 3}, {}}, h[2][3] = {{4, 5, 6}, {}};
            const bool ok = d::resident_exchange(
                [&](int r) { v[1][r] = h[0][r]; return calls++ != fault; },
                [&](int r) { h[1][r] = v[0][r]; return calls++ != fault; },
                [&] { ++fences; return fault != 6; });
            CHECK(fences == 1 && ok == (fault == 7));
            for (int r = 0; r < 3; ++r) {
                CHECK(v[0][r] == 1 + r && h[0][r] == 4 + r);
                if (ok) CHECK(v[1][r] == h[0][r] && h[1][r] == v[0][r]);
            }
        }
    }
    {   // each requirement alone, and what it says when it is not met
        struct Case {
            const char* what;
            void (*break_it)(d::StrictResidentConfig&);
            const char* why_has;
        };
        const Case cases[] = {
            {"a non-GGUF pack", [](d::StrictResidentConfig& c) { c.gguf = false; }, "GGUF"},
            {"DS4_REQUIRE_ALL_RAM unset", [](d::StrictResidentConfig& c) { c.require_all_ram = false; },
             "DS4_REQUIRE_ALL_RAM=1"},
            {"--mmap-experts auto", [](d::StrictResidentConfig& c) { c.mmap_experts = -1; }, "--mmap-experts off"},
            {"--mmap-experts on", [](d::StrictResidentConfig& c) { c.mmap_experts = 1; }, "--mmap-experts off"},
            {"the expert cache on", [](d::StrictResidentConfig& c) { c.expert_cache = true; }, "--no-expert-cache"},
            {"the RAM store on", [](d::StrictResidentConfig& c) { c.ssd_store = true; }, "RAM store off"},
            {"the copy swap on", [](d::StrictResidentConfig& c) { c.copy_swap = true; }, "copy swap off"},
            {"the RAM tier on", [](d::StrictResidentConfig& c) { c.ram_tier = true; }, "RAM tier off"},
            {"DS4_COPY_PIN=0", [](d::StrictResidentConfig& c) { c.copy_pin_off = true; }, "DS4_COPY_PIN=0"},
        };
        for (const Case& x : cases) {
            d::StrictResidentConfig c = good();
            x.break_it(c);
            std::string why;
            CHECK(!d::strict_resident_config_ok(c, why));
            CHECK(why.find(x.why_has) != std::string::npos);
        }
    }
    {   // no CPU-lane experts at all (every one in VRAM): ok, the pinning not required
        d::StrictResidentTiers t;   // cpu = copied = 0
        d::StrictResidentChunks ch;
        const d::StrictResidentResult r = d::strict_resident_check(t, ch);
        CHECK(r.ok);
        CHECK(!r.need_pin);
        CHECK(r.why.empty());
        CHECK(r.n_chunks == 0 && r.n_pinned == 0);
    }
    {   // every CPU-lane expert copied and every chunk holding copies pinned: ok, with the numbers
        d::StrictResidentTiers t;
        t.cpu = 4;
        t.cpu_bytes = 4e9;
        t.copied = 4;
        t.copied_bytes = 4e9;
        d::StrictResidentChunks ch;
        ch.holds = {1, 1, 0};        // the third chunk holds no copy (a spare the strict run never has)
        ch.pinned = {1, 1, 0};
        ch.bytes = {1000000000, 2000000000, 4000000000};
        const d::StrictResidentResult r = d::strict_resident_check(t, ch);
        CHECK(r.ok);
        CHECK(r.need_pin);
        CHECK(r.n_chunks == 2 && r.n_pinned == 2);
        CHECK(r.chunk_gb > 2.9 && r.chunk_gb < 3.1);
        CHECK(r.pinned_gb > 2.9 && r.pinned_gb < 3.1);
    }
    {   // a CPU-lane expert without its copy: refused, with the count and the bytes missing
        d::StrictResidentTiers t;
        t.cpu = 10;
        t.cpu_bytes = 10e9;
        t.copied = 7;
        t.copied_bytes = 7e9;
        d::StrictResidentChunks ch;   // (no chunks: the copies that exist are not the point - the missing are)
        const d::StrictResidentResult r = d::strict_resident_check(t, ch);
        CHECK(!r.ok);
        CHECK(r.why.find("3 of 10 CPU-lane experts") != std::string::npos);
        CHECK(r.why.find("3.0 GB") != std::string::npos);
    }
    {   // copies exist but no chunk holds one (the arena never got them): refused
        d::StrictResidentTiers t;
        t.cpu = 2;
        t.cpu_bytes = 2e9;
        t.copied = 2;
        t.copied_bytes = 2e9;
        d::StrictResidentChunks ch;
        ch.holds = {0, 0};
        ch.pinned = {0, 0};
        ch.bytes = {1000000000, 1000000000};
        const d::StrictResidentResult r = d::strict_resident_check(t, ch);
        CHECK(!r.ok);
        CHECK(r.why.find("no chunk") != std::string::npos);
        CHECK(r.need_pin);
    }
    {   // incomplete pinning - a chunk that failed to register, DS4_COPY_PIN's staging, pin by need's cap: refused
        // with the count and the GB of the copies' chunks
        d::StrictResidentTiers t;
        t.cpu = 3;
        t.cpu_bytes = 3e9;
        t.copied = 3;
        t.copied_bytes = 3e9;
        d::StrictResidentChunks ch;
        ch.holds = {1, 1, 1};
        ch.pinned = {1, 0, 0};       // (the pin stopped at the first chunk that would not register)
        ch.bytes = {1000000000, 2000000000, 3000000000};
        const d::StrictResidentResult r = d::strict_resident_check(t, ch);
        CHECK(!r.ok);
        CHECK(r.need_pin);
        CHECK(r.n_chunks == 3 && r.n_pinned == 1);
        CHECK(r.why.find("2 of 3 chunks") != std::string::npos);
        CHECK(r.why.find("1.0 of 6.0 GB pinned") != std::string::npos);
    }
    {   // a pin state shorter than the chunks (zc_chunk not yet sized): the chunks beyond it count unpinned
        d::StrictResidentTiers t;
        t.cpu = 1;
        t.copied = 1;
        d::StrictResidentChunks ch;
        ch.holds = {1};
        ch.pinned = {};              // (pinning never ran)
        ch.bytes = {1000000000};
        const d::StrictResidentResult r = d::strict_resident_check(t, ch);
        CHECK(!r.ok);
        CHECK(r.why.find("1 of 1 chunks") != std::string::npos);
    }
    if (fails == 0) std::printf("ds4_strict_resident_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}