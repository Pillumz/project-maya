// Optional 1214 CPU expert rows. As in iq_avx512_one.cpp, a grid entry's eight bytes
// fit in one word; as in iq1v_rows.cpp, signs and scales stay vectorized. Only for
// an expert picked once, even within a larger verification window. No weight repack.
namespace iq2_lut {
struct Tables {
    alignas(64) uint16_t codes[256]{};
    alignas(64) uint8_t indices[64]{}, fields[64]{}, bits[64]{};
    alignas(64) uint16_t repeat[4][32]{}, scales[4][32]{};
    alignas(64) uint64_t signs[4][8]{};
    bool valid = true;
    Tables() {
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 8; ++j) {
                const int b = (iq2xxs_grid[i] >> (8 * j)) & 255;
                if (b != 8 && b != 25 && b != 43) valid = false;
                codes[i] |= uint16_t((b == 8 ? 0 : b == 25 ? 1 : 2) << (2 * j));
            }
        // Each qword starts with four indices, followed by 4 x 7 sign bits and one scale.
        for (int j = 0; j < 64; ++j) {
            indices[j] = uint8_t(8 * (j / 8) + j % 8 / 2);
            fields[j] = uint8_t(32 + 7 * (j % 4));
            bits[j] = uint8_t(j % 32);
        }
        for (int p = 0; p < 4; ++p) {
            for (int j = 0; j < 32; ++j) {
                repeat[p][j] = uint16_t(8 * p + j / 4);
                scales[p][j] = uint16_t(4 * (2 * p + j / 16));
            }
            for (int j = 0; j < 8; ++j) signs[p][j] = uint64_t(2 * p + j / 4);
        }
    }
};
static const Tables& tables() {
    static const Tables tab;
    return tab;
}

IQX_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512bitalg,avx512vnni,bmi2,avx2,fma,f16c")
static void rows(const uint8_t* w, size_t rb, int n, const void* act, float* out, int r0, int r1) {
    const auto* y = static_cast<const block_q8_K*>(act);
    const Tables& tab = tables();
    __m512i T[8];
    for (int i = 0; i < 8; ++i) T[i] = _mm512_load_si512(tab.codes + 32 * i);
    const __m512i ks0 = _mm512_loadu_si512(ksigns_iq2xs), ks1 = _mm512_loadu_si512(ksigns_iq2xs + 64);
    const __m512i ctl = _mm512_set1_epi64(0x0e0c0a0806040200LL);
    const __m512i lut = _mm512_set4_epi32(0, 0, 0, 0x002b1908);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + size_t(r) * rb;
        __m256 sum = _mm256_setzero_ps();
        for (int i = 0; i < n / QK_K; ++i) {
            const uint8_t* b = row + size_t(i) * sizeof(block_iq2_xxs);
            const __m512i q = _mm512_loadu_si512(b + 2);
            const __m512i idx = _mm512_maskz_permutexvar_epi8(0x5555555555555555ull, _mm512_load_si512(tab.indices), q);
            const __m512i packed = lookup<4>(T, idx);
            // permutex2var uses the low 7 bits: each field maps to its exact ggml sign byte.
            const __m512i fields = _mm512_multishift_epi64_epi8(_mm512_load_si512(tab.fields), q);
            const __m512i signs = _mm512_permutex2var_epi8(ks0, fields, ks1);
            const __m512i scales = _mm512_or_si512(_mm512_srli_epi64(q, 59), _mm512_set1_epi64(1));
            __m512i acc = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) {
                const __m512i rep = _mm512_permutexvar_epi16(_mm512_load_si512(tab.repeat[p]), packed);
                const __m512i codes = _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl, rep), _mm512_set1_epi8(3));
                const __m512i g = _mm512_shuffle_epi8(lut, codes);
                const __m512i s = _mm512_permutexvar_epi64(_mm512_load_si512(tab.signs[p]), signs);
                const __mmask64 neg = _mm512_bitshuffle_epi64_mask(s, _mm512_load_si512(tab.bits));
                const __m512i scale = _mm512_permutexvar_epi16(_mm512_load_si512(tab.scales[p]), scales);
                const __m512i v = _mm512_loadu_si512(y[i].qs + 64 * p);
                // Pair sums are bounded by 2 * 43 * 128; fold to ggml's 8 lanes before conversion.
                const __m512i d = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(v, neg, _mm512_setzero_si512(), v));
                acc = _mm512_dpwssd_epi32(acc, d, scale);
            }
            uint16_t h;
            std::memcpy(&h, b, sizeof h);
            const float dx = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
            sum = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[i].d), _mm256_cvtepi32_ps(fold(acc)), sum);
        }
        out[r - r0] = 0.125f * hsum_ggml(sum);
    }
}

static bool enabled() {
    static const bool ok = [] {
        const char* flag = std::getenv("MAYA_DS4_IQ2XXS_LUT");
        if (!flag || std::strcmp(flag, "1") != 0) return false;
        if (!isa().z512 || !isa().f16c || iq1v_disabled_by_env("DS4_FAST_IQ2XXS") || !tables().valid) return false;
        // Several independent rows include both normal and subnormal activation scales.
        auto check = [](const uint8_t* w, size_t rb, int n, const void* const* a, int nt, float* const* o, int r0, int r1) {
            for (int t = 0; t < nt; ++t) rows(w, rb, n, a[t], o[t], r0, r1);
        };
        if (!iq1v_check_exact(GGML_TYPE_IQ2_XXS, check)) {
            std::fprintf(stderr, "ds4: IQ2_XXS LUT failed exact check, keeping original rows\n");
            return false;
        }
        std::fprintf(stderr, "ds4: IQ2_XXS LUT exact nt=1, 5120x2304 CPU rows enabled\n");
        return true;
    }();
    return ok;
}
static bool use(const IqCpu& f, int nt) {
    return f.n_embd == 5120 && f.n_ff == 2304 && nt == 1 && enabled();
}
}  // namespace iq2_lut
