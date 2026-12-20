// Project Maya - NemoChonk. Linux PMU topology for optional IQ3_S dispatch.
#pragma once

#if defined(__linux__) && defined(__x86_64__)
#include <charconv>
#include <sched.h>
#include <string>

namespace nc::iq_hybrid {

// sysfs CPU lists use logical IDs, including SMT siblings and holes. Keep
// only the CPUs the initializing thread may use; reject truncated masks.
inline bool parse_class(const std::string & list, const cpu_set_t & allowed, cpu_set_t & mask) {
    CPU_ZERO(&mask);
    const char * p = list.data(), * end = p + list.size();
    auto number = [&](unsigned & n) {
        const auto r = std::from_chars(p, end, n);
        p = r.ptr;
        return r.ec == std::errc{} && n < CPU_SETSIZE;
    };
    for (;;) {
        unsigned lo, hi;
        if (!number(lo)) { return false; }
        hi = lo;
        if (p != end && *p == '-') {
            ++p;
            if (!number(hi) || hi < lo) { return false; }
        }
        for (unsigned cpu = lo; cpu <= hi; ++cpu) {
            if (!CPU_ISSET(cpu, &allowed)) { continue; }
            CPU_SET(cpu, &mask);
        }
        if (p == end) { return CPU_COUNT(&mask) != 0; }
        if (*p++ != ',') { return false; }
    }
}

struct Classes {
    cpu_set_t p{}, e{};

    bool init(const std::string & core, const std::string & atom, const cpu_set_t & allowed) {
        if (!parse_class(core, allowed, p) || !parse_class(atom, allowed, e)) { return false; }
        cpu_set_t overlap;
        CPU_AND(&overlap, &p, &e);
        return !CPU_COUNT(&overlap);
    }
};

// Spread probes over each allowed class. A busy CPU or a frequency ramp
// can spoil one measurement. Require two matching, decisive results.
template <typename Probe>
inline auto choose(const cpu_set_t & mask, const Probe & probe) -> decltype(probe(0)) {
    const int count = CPU_COUNT(&mask);
    using Fn = decltype(probe(0));
    Fn votes[3] = {};
    for (int i = 0; i < 3; ++i) {
        int index = count * (2 * i + 1) / 6;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &mask) && index-- == 0) {
                votes[i] = probe(cpu);
                break;
            }
        }
        for (int j = 0; j < i; ++j) {
            if (votes[i] && votes[i] == votes[j]) { return votes[i]; }
        }
    }
    return nullptr;
}

// Only one class needs a different kernel from the process-wide default.
template <typename Fn>
struct Dispatch {
    cpu_set_t override_cpus;
    Fn normal, other;

    Dispatch(const Classes & cores, Fn p_rows, Fn e_rows, Fn fallback)
        : override_cpus(p_rows != fallback ? cores.p : cores.e), normal(fallback),
          other(p_rows != fallback ? p_rows : e_rows) {}

    Fn select(bool iq3_s, int cpu) const {
        return iq3_s && cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &override_cpus) ? other : normal;
    }
};

}  // namespace nc::iq_hybrid
#endif
