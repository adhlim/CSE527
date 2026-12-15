// Unified exact-MNN matching benchmark for 64-D (XFeat) and 256-D (SuperPoint) descriptors. One source, one loop structure, four arms:
//   float_fused  : float32 cosine (-dot on unit vectors), FMA
//   int8_dot     : per-tensor symmetric int8, integer dot product
//   byte8_L1     : 8-bin index, one byte per dimension, sum |a-b| (_mm256_sad_epu8)
//   thermo_avx2  : 8-level thermometer code (7 bits/dim: 56 B for 64-D, 224 B for 256-D), XOR + AVX2 nibble-LUT popcount (== byte L1 distance)
// One query image (1000 descriptors) vs K images (1000 each; real pool tiled when K exceeds it). Threads own disjoint database rows;
// per-thread row best merged by (value, smallest index). Ties -> smallest index in all arms. thermo == byte L1 MNN sets are checked for every K,
// and byte L1 against a scalar reference at K=1.
// usage: bench_all DATA_DIR D OUT.csv THREADS REPS KS(comma list) [FLOAT_LIMIT_BYTES]
//   DATA_DIR holds query.f32 (1000 x D), pool.f32 (R x D), et.f32 (7 x D, edge k of dimension d at [k*D+d])
#include <immintrin.h>
#include <omp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <sstream>
#include <string>
#include <vector>
#include <limits>

template <class T> static std::vector<T> readbin(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<T> v(n / sizeof(T)); if (fread(v.data(), 1, n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", p.c_str()); exit(2); } fclose(f); return v;
}
template <class T> static std::vector<T> tile_to(const std::vector<T>& a, size_t rows, size_t m, size_t w) {
  std::vector<T> o(m * w); for (size_t i = 0; i < m; i++) memcpy(&o[i * w], &a[(i % rows) * w], w * sizeof(T)); return o;
}
template <class V> struct Best { V v; int j; };
template <class V, class F> static void mnn(int n, int m, int T, F dist, int* ab, int* ba) {
  std::vector<std::vector<Best<V>>> rb(T, std::vector<Best<V>>(n, {std::numeric_limits<V>::max(), 0}));
  #pragma omp parallel num_threads(T)
  { int t = omp_get_thread_num(); auto& r = rb[t];
    #pragma omp for schedule(static)
    for (int j = 0; j < m; j++) { V cb = std::numeric_limits<V>::max(); int ci = 0;
      for (int i = 0; i < n; i++) { V d = dist(i, j); if (d < cb) { cb = d; ci = i; } if (d < r[i].v) { r[i].v = d; r[i].j = j; } }
      ba[j] = ci; } }
  for (int i = 0; i < n; i++) { Best<V> b = rb[0][i]; for (int t = 1; t < T; t++) { auto& c = rb[t][i]; if (c.v < b.v || (c.v == b.v && c.j < b.j)) b = c; } ab[i] = b.j; }
}
static int count_mutual(const std::vector<int>& ab, const std::vector<int>& ba) { int c = 0; for (size_t i = 0; i < ab.size(); i++) c += (ba[ab[i]] == (int)i); return c; }
struct Stat { double med, mn, iqr; };
template <class F> static Stat bench(F fn, int reps, int warm) {
  for (int i = 0; i < warm; i++) fn(); std::vector<double> v;
  for (int i = 0; i < reps; i++) { auto s = std::chrono::steady_clock::now(); fn(); v.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count()); }
  std::sort(v.begin(), v.end()); size_t n = v.size(); return {v[n / 2], v[0], v[(3 * (n - 1)) / 4] - v[(n - 1) / 4]};
}

template <int D> struct K {
  static constexpr int NT = 7, TB = D * NT / 8, TW = TB / 8;   // thermometer bytes / 64-bit words
  static inline float d_float(const float* a, const float* b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int k = 0; k < D; k += 16) { s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), s0); s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), s1); }
    s0 = _mm256_add_ps(s0, s1); __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1)); h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h);
    return -_mm_cvtss_f32(h);
  }
  static inline int d_dot8(const int8_t* a, const int8_t* b) {
    __m256i acc = _mm256_setzero_si256();
    for (int k = 0; k < D; k += 16) { __m256i x = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(a + k))), y = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(b + k))); acc = _mm256_add_epi32(acc, _mm256_madd_epi16(x, y)); }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1)); s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s); return -_mm_cvtsi128_si32(s);
  }
  static inline int d_l1(const uint8_t* a, const uint8_t* b) {
    __m256i z = _mm256_setzero_si256(), acc = z;
    for (int k = 0; k < D; k += 32) { __m256i x = _mm256_loadu_si256((const __m256i*)(a + k)), y = _mm256_loadu_si256((const __m256i*)(b + k));
      acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_sub_epi8(_mm256_max_epu8(x, y), _mm256_min_epu8(x, y)), z)); }
    __m128i s = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1)); return (int)(_mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1));
  }
  static inline int d_pop(const uint64_t* a, const uint64_t* b) {   // TB bytes: full 32-byte blocks by nibble-LUT popcount, the remainder by 64-bit popcnt
    const __m256i lut = _mm256_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4, 0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4), low = _mm256_set1_epi8(0x0f);
    int c = 0;
    if (TB >= 32) { __m256i acc = _mm256_setzero_si256();
      for (int k = 0; k < TB / 32; k++) { __m256i x = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(a + 4 * k)), _mm256_loadu_si256((const __m256i*)(b + 4 * k)));
        acc = _mm256_add_epi8(acc, _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x, low)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), low)))); }
      __m256i s = _mm256_sad_epu8(acc, _mm256_setzero_si256()); __m128i t = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)); c = (int)(_mm_cvtsi128_si64(t) + _mm_extract_epi64(t, 1)); }
    for (int k = (TB / 32) * 4; k < TW; k++) c += (int)_mm_popcnt_u64(a[k] ^ b[k]);
    return c;
  }
  static void encode(const float* x, const float* et, size_t n, uint8_t* bins, uint64_t* th) {
    for (size_t i = 0; i < n; i++) { uint64_t* w = th + i * TW; memset(w, 0, TW * 8);
      for (int d = 0; d < D; d++) { int c = 0; for (int k = 0; k < NT; k++) c += x[i * D + d] > et[k * D + d]; bins[i * D + d] = (uint8_t)c;
        for (int k = 0; k < c; k++) { int bit = d * NT + k; w[bit >> 6] |= 1ull << (bit & 63); } } }
  }
  static int run(const std::string& DIR, FILE* fo, int T, int reps_arg, const std::string& ks, double flimit) {
    auto query = readbin<float>(DIR + "/query.f32"), pool = readbin<float>(DIR + "/pool.f32"), et = readbin<float>(DIR + "/et.f32");
    const int N = 1000; size_t prow = pool.size() / D, real_images = prow / 1000;
    if (query.size() != (size_t)N * D || et.size() != (size_t)NT * D) { fprintf(stderr, "bad data sizes for D=%d\n", D); return 6; }
    float mx = 0; for (float v : query) mx = std::max(mx, std::fabs(v)); for (float v : pool) mx = std::max(mx, std::fabs(v)); float inv = 127.f / mx;   // per-tensor symmetric int8
    std::vector<uint8_t> qb(N * D), pb(prow * D); std::vector<uint64_t> qt(N * TW), pt(prow * TW); std::vector<int8_t> q8(N * D), p8(prow * D);
    encode(query.data(), et.data(), N, qb.data(), qt.data()); encode(pool.data(), et.data(), prow, pb.data(), pt.data());
    for (size_t i = 0; i < q8.size(); i++) q8[i] = (int8_t)std::lrintf(std::max(-127.f, std::min(127.f, query[i] * inv)));
    for (size_t i = 0; i < p8.size(); i++) p8[i] = (int8_t)std::lrintf(std::max(-127.f, std::min(127.f, pool[i] * inv)));
    { int m = 1000; std::vector<int> ab(N), ba(m), rab(N), rba(m, 0); std::vector<int> best(m, 1 << 30);
      mnn<int>(N, m, T, [&](int i, int j) { return d_l1(qb.data() + (size_t)i * D, pb.data() + (size_t)j * D); }, ab.data(), ba.data());
      std::vector<int> bi(m, N);
      for (int i = 0; i < N; i++) { int b = 1 << 30, bj = 0;
        for (int j = 0; j < m; j++) { int d = 0; for (int k = 0; k < D; k++) d += abs((int)qb[i * D + k] - (int)pb[(size_t)j * D + k]);
          if (d < b) { b = d; bj = j; } if (d < best[j]) { best[j] = d; bi[j] = i; } } rab[i] = bj; }
      if (ab != rab || ba != bi) { fprintf(stderr, "VERIFY FAILED: byte L1 differs from scalar reference (D=%d)\n", D); return 4; }
      fprintf(stderr, "D=%d verify OK: byte L1 MNN == scalar reference (K=1)\n", D); }
    std::stringstream ss(ks); std::string tok;
    while (std::getline(ss, tok, ',')) {
      size_t Kimg = atol(tok.c_str()), m = Kimg * 1000; int tiled = Kimg > real_images; int reps = Kimg <= 10 ? std::max(reps_arg, 15) : Kimg <= 100 ? std::max(reps_arg, 7) : reps_arg;
      auto dbb = tile_to(pb, prow, m, D); auto dbt = tile_to(pt, prow, m, TW); auto db8 = tile_to(p8, prow, m, D);
      std::vector<float> db; bool havef = m * D * 4.0 <= flimit; if (havef) db = tile_to(pool, prow, m, D);
      std::vector<int> ab(N), ba(m);
      int warm = (Kimg >= 5000) ? 0 : 1;
      auto run1 = [&](const char* name, int bpd, auto fn) {
        Stat s = bench(fn, reps, warm); fn(); int mu = count_mutual(ab, ba);
        fprintf(fo, "%d,%zu,%zu,%d,%s,%d,%d,%.1f,%.3f,%.3f,%.3f,%d\n", D, Kimg, m, tiled, name, T, bpd, m * (double)bpd / 1e6, s.med, s.mn, s.iqr, mu); fflush(fo);
        fprintf(stderr, "D=%d K=%zu %-12s %10.2f ms (min %.2f, iqr %.2f) mutual=%d\n", D, Kimg, name, s.med, s.mn, s.iqr, mu); };
      if (havef) run1("float_fused", D * 4, [&] { mnn<float>(N, (int)m, T, [&](int i, int j) { return d_float(query.data() + (size_t)i * D, db.data() + (size_t)j * D); }, ab.data(), ba.data()); });
      else fprintf(stderr, "D=%d K=%zu float skipped (needs %.2f GB)\n", D, Kimg, m * D * 4.0 / 1e9);
      run1("int8_dot", D, [&] { mnn<int>(N, (int)m, T, [&](int i, int j) { return d_dot8(q8.data() + (size_t)i * D, db8.data() + (size_t)j * D); }, ab.data(), ba.data()); });
      run1("byte8_L1", D, [&] { mnn<int>(N, (int)m, T, [&](int i, int j) { return d_l1(qb.data() + (size_t)i * D, dbb.data() + (size_t)j * D); }, ab.data(), ba.data()); });
      std::vector<int> abL1 = ab, baL1 = ba;
      run1("thermo_avx2", TB, [&] { mnn<int>(N, (int)m, T, [&](int i, int j) { return d_pop(qt.data() + (size_t)i * TW, dbt.data() + (size_t)j * TW); }, ab.data(), ba.data()); });
      if (ab != abL1 || ba != baL1) { fprintf(stderr, "VERIFY FAILED: thermometer != byte L1 (D=%d K=%zu)\n", D, Kimg); return 4; }
      fprintf(stderr, "D=%d K=%zu verify OK: thermometer MNN == byte L1 MNN\n", D, Kimg);
    }
    return 0;
  }
};

int main(int argc, char** argv) {
  if (argc < 7) { fprintf(stderr, "usage: %s DATA D OUT.csv THREADS REPS KS [FLOAT_LIMIT]\n", argv[0]); return 1; }
  std::string DIR = argv[1]; int D = atoi(argv[2]); const char* out = argv[3]; int T = atoi(argv[4]), reps = atoi(argv[5]); double flimit = argc > 7 ? atof(argv[7]) : 3.0e9;
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("popcnt")) { fprintf(stderr, "AVX2+FMA+POPCNT required\n"); return 3; }
  FILE* fo = fopen(out, "a"); if (!fo) { fprintf(stderr, "cannot write %s\n", out); return 5; }
  if (ftell(fo) == 0) fprintf(fo, "D,images,db_descriptors,tiled,method,threads,bytes_per_desc,db_MB,median_ms,min_ms,iqr_ms,mutual\n");
  int rc = (D == 64) ? K<64>::run(DIR, fo, T, reps, argv[6], flimit) : (D == 256) ? K<256>::run(DIR, fo, T, reps, argv[6], flimit) : 7;
  fclose(fo); return rc;
}
