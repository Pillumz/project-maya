// Project Maya - nemochonk
// Compare the available VNNI IQ3_S kernels with AVX2 and check the selected tier.
#include "nc_cpu_iq_moe.h"
#include "nc_iq_hybrid.h"

#include <cstdio>

#if defined(__linux__) && defined(__x86_64__)
static bool test_cpu_classes() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    for (int cpu : {1, 4, 9, 17}) { CPU_SET(cpu, &allowed); }
    nc::iq_hybrid::Classes c;
    if (!c.init("0,4-6,8-9", "1-3,17", allowed) ||
        CPU_COUNT(&c.p) != 2 || CPU_COUNT(&c.e) != 2 || !CPU_ISSET(9, &c.p) || !CPU_ISSET(17, &c.e)) {
        return false;
    }
    const auto gather = +[]() { return 1; };
    const auto blend = +[]() { return 0; };
    int calls = 0;
    auto noisy = [&](int cpu) -> int (*)() {
        ++calls;
        return cpu == 9 ? gather : (cpu == 1 ? nullptr : blend);
    };
    if (nc::iq_hybrid::choose(allowed, noisy) != nullptr || calls != 3) { return false; }
    calls = 0;
    if (nc::iq_hybrid::choose(c.p, noisy) != gather || calls != 3) { return false; }
    for (const auto fallback : {gather, blend}) {
        const nc::iq_hybrid::Dispatch<int (*)()> dispatch(c, gather, blend, fallback);
        if (dispatch.select(true, 4) != gather || dispatch.select(true, 9) != gather ||
            dispatch.select(true, 1) != blend || dispatch.select(true, 17) != blend ||
            dispatch.select(false, 1) != fallback || dispatch.select(false, 4) != fallback ||
            dispatch.select(true, 0) != fallback || dispatch.select(true, -1) != fallback ||
            dispatch.select(true, CPU_SETSIZE) != fallback) { return false; }
    }
    for (const char * bad : {"", "3", "4", "1,", "-1", "1-", "9-1", "1,2?", "1,999999999999"}) {
        if (c.init("4-6", bad, allowed)) { return false; }
    }
    return !c.init("0,2", "1-3", allowed);
}
#endif

int main() {
#if defined(__linux__) && defined(__x86_64__)
    if (!test_cpu_classes()) { std::fprintf(stderr, "FAIL: hybrid CPU lists\n"); return 1; }
    cpu_set_t before, after;
    const bool have_mask = sched_getaffinity(0, sizeof(before), &before) == 0;
#endif
    const int bad = nc::iq_cpu_tier_selftest(true);
    std::printf("selected IQ CPU tier: %s\n", nc::iq_cpu_tier_name());
#if defined(__linux__) && defined(__x86_64__)
    if (have_mask && (sched_getaffinity(0, sizeof(after), &after) != 0 || !CPU_EQUAL(&before, &after))) {
        std::fprintf(stderr, "FAIL: caller affinity changed\n"); return 1;
    }
#endif
    if (bad < 0) { std::printf("SKIP: no VNNI IQ tier on this CPU\n"); return 0; }
    std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
