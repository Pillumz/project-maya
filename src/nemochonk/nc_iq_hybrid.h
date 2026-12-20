// Project Maya - NemoChonk. Linux PMU topology for optional IQ3_S dispatch.
#pragma once

#if defined(__linux__) && defined(__x86_64__)
#include <charconv>
#include <sched.h>
#include <string>

namespace nc::iq_hybrid {

// sysfs CPU lists use logical IDs, including SMT siblings and holes. Keep
// only the CPUs the initializing thread may use; reject truncated masks.
inline int parse_class(const std::string & list, const cpu_set_t & allowed, cpu_set_t & mask) {
    CPU_ZERO(&mask);
    const char * p = list.data(), * end = p + list.size();
    int first = -1;
    auto number = [&](unsigned & n) {
        const auto r = std::from_chars(p, end, n);
        p = r.ptr;
        return r.ec == std::errc{} && n < CPU_SETSIZE;
    };
    for (;;) {
        unsigned lo, hi;
        if (!number(lo)) { return -1; }
        hi = lo;
        if (p != end && *p == '-') {
            ++p;
            if (!number(hi) || hi < lo) { return -1; }
        }
        for (unsigned cpu = lo; cpu <= hi; ++cpu) {
            if (!CPU_ISSET(cpu, &allowed)) { continue; }
            if (first < 0) { first = (int) cpu; }
            CPU_SET(cpu, &mask);
        }
        if (p == end) { return first; }
        if (*p++ != ',') { return -1; }
    }
}

struct Classes {
    cpu_set_t p{}, e{};
    int p_cpu = -1, e_cpu = -1;

    bool init(const std::string & core, const std::string & atom, const cpu_set_t & allowed) {
        p_cpu = parse_class(core, allowed, p);
        e_cpu = parse_class(atom, allowed, e);
        cpu_set_t overlap;
        CPU_AND(&overlap, &p, &e);
        return p_cpu >= 0 && e_cpu >= 0 && !CPU_COUNT(&overlap);
    }
};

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
