// 256-d (SuperPoint) exact-MNN matching speed: float cosine vs byte-index L1 vs thermometer XOR/popcount. Standalone C++ (AVX2/FMA/POPCNT, OpenMP).
// One query image (1000 descriptors) vs K images (1000 descriptors each; the pool of real descriptors is tiled when K exceeds it).
// All arms use the same loop structure: threads own disjoint ranges of database rows j, scan the 1000 queries, keep per-j column best
// and per-thread row best, then merge row best with (value, smallest index). Ties -> smallest index, identical in all arms.
// byte L1 and thermometer Hamming are the same distance, so their MNN sets must be identical (checked on every K).
// usage: bench_sp DATA_DIR OUT.csv THREADS REPS KS(comma list) [FLOAT_LIMIT_BYTES]
#include <immintrin.h>
#include <omp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <sstream>
#include <string>
#include <vector>
#include <limits>

static const int D = 256, LV = 8, NT = LV - 1, TW = D * NT / 64;   // 28 uint64 words = 224 B per thermometer code

template <class T> static std::vector<T> readbin(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<T> v(n / sizeof(T)); if (fread(v.data(), 1, n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", p.c_str()); exit(2); } fclose(f); return v;
}
template <class T> static std::vector<T> tile_to(const std::vector<T>& a, size_t rows, size_t m, size_t w) {
  std::vector<T> o(m * w); for (size_t i = 0; i < m; i++) memcpy(&o[i * w], &a[(i % rows) * w], w * sizeof(T)); return o;
}
// ---- distances (smaller is better) ----
static inline float d_float(const float* a, const float* b) {   // -dot on unit vectors
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  for (int k = 0; k < D; k += 16) { s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), s0); s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), s1); }
  s0 = _mm256_add_ps(s0, s1); __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1)); h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h);
  return -_mm_cvtss_f32(h);
}
static inline int d_l1(const uint8_t* a, const uint8_t* b) {
  __m256i z = _mm256_setzero_si256(), acc = z;
  for (int k = 0; k < D; k += 32) { __m256i x = _mm256_loadu_si256((const __m256i*)(a + k)), y = _mm256_loadu_si256((const __m256i*)(b + k));
    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_sub_epi8(_mm256_max_epu8(x, y), _mm256_min_epu8(x, y)), z)); }
  __m128i s = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1)); return (int)(_mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1));
}
static inline int d_pop(const uint64_t* a, const uint64_t* b) {
  int c = 0; for (int k = 0; k < TW; k++) c += (int)_mm_popcnt_u64(a[k] ^ b[k]); return c;
}
// AVX2 nibble-LUT popcount of a^b over 224 B = 7 ymm (db row held in registers by the caller loop is not required; loads hit L1)
static inline int d_pop_avx2(const uint64_t* a, const uint64_t* b) {
  const __m256i lut = _mm256_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4, 0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4), low = _mm256_set1_epi8(0x0f);
  __m256i acc = _mm256_setzero_si256();
  for (int k = 0; k < 7; k++) {
    __m256i x = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(a + 4 * k)), _mm256_loadu_si256((const __m256i*)(b + 4 * k)));
    __m256i c = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x, low)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), low)));
    acc = _mm256_add_epi8(acc, c); }                       // <= 7*8 = 56 per byte, no overflow
  __m256i s = _mm256_sad_epu8(acc, _mm256_setzero_si256()); __m128i t = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
  return (int)(_mm_cvtsi128_si64(t) + _mm_extract_epi64(t, 1));
}
template <class V> struct Best { V v; int j; };
// generic fused MNN: ab[i] = argmin_j d(i,j), ba[j] = argmin_i d(i,j), smallest index on ties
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
static void encode(const float* x, const float* et, size_t n, uint8_t* bins, uint64_t* th) {   // et[k*D+d]; code = count(x > edge)
  for (size_t i = 0; i < n; i++) { uint64_t* w = th + i * TW; memset(w, 0, TW * 8);
    for (int d = 0; d < D; d++) { int c = 0; for (int k = 0; k < NT; k++) c += x[i * D + d] > et[k * D + d]; bins[i * D + d] = (uint8_t)c;
      for (int k = 0; k < c; k++) { int bit = d * NT + k; w[bit >> 6] |= 1ull << (bit & 63); } } }   // thermometer: bits 0..c-1 set
}
int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s DATA OUT.csv THREADS REPS KS [FLOAT_LIMIT]\n", argv[0]); return 1; }
  std::string DIR = argv[1]; const char* out = argv[2]; int T = atoi(argv[3]), reps = atoi(argv[4]); double flimit = argc > 6 ? atof(argv[6]) : 3.5e9;
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("popcnt")) { fprintf(stderr, "AVX2+FMA+POPCNT required\n"); return 3; }
  auto query = readbin<float>(DIR + "/query.f32"), pool = readbin<float>(DIR + "/pool.f32"), et = readbin<float>(DIR + "/et.f32");
  const int N = 1000; size_t prow = pool.size() / D, real_images = prow / 1000;
  std::vector<uint8_t> qb(N * D), pb(prow * D); std::vector<uint64_t> qt(N * TW), pt(prow * TW);
  encode(query.data(), et.data(), N, qb.data(), qt.data()); encode(pool.data(), et.data(), prow, pb.data(), pt.data());
  FILE* fo = fopen(out, "a"); if (!fo) { fprintf(stderr, "cannot write %s\n", out); return 5; }
  if (ftell(fo) == 0) fprintf(fo, "images,db_descriptors,tiled,method,threads,bytes_per_desc,db_MB,median_ms,min_ms,iqr_ms,mutual\n");
  std::stringstream ss(argv[5]); std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t K = atol(tok.c_str()), m = K * 1000; int tiled = K > real_images;
    auto dbb = tile_to(pb, prow, m, D); auto dbt = tile_to(pt, prow, m, TW);
    std::vector<float> db; bool havef = m * D * 4.0 <= flimit; if (havef) db = tile_to(pool, prow, m, D);
    std::vector<int> ab(N), ba(m), ab2(N), ba2(m);
    int warm = (K >= 5000) ? 0 : 1;
    auto run = [&](const char* name, int bpd, auto fn) {
      Stat s = bench(fn, reps, warm); fn(); int mu = count_mutual(ab, ba);
      fprintf(fo, "%zu,%zu,%d,%s,%d,%d,%.1f,%.2f,%.2f,%.2f,%d\n", K, m, tiled, name, T, bpd, m * (double)bpd / 1e6, s.med, s.mn, s.iqr, mu); fflush(fo);
      fprintf(stderr, "K=%zu %-14s %10.2f ms (min %.2f, iqr %.2f) mutual=%d\n", K, name, s.med, s.mn, s.iqr, mu); };
    if (havef) run("float_fused", D * 4, [&] { mnn<float>(N, (int)m, T, [&](int i, int j) { return d_float(query.data() + (size_t)i * D, db.data() + (size_t)j * D); }, ab.data(), ba.data()); });
    else fprintf(stderr, "K=%zu float skipped (needs %.2f GB)\n", K, m * D * 4.0 / 1e9);
    run("byte8_L1", D, [&] { mnn<int>(N, (int)m, T, [&](int i, int j) { return d_l1(qb.data() + (size_t)i * D, dbb.data() + (size_t)j * D); }, ab.data(), ba.data()); });
    std::vector<int> abL1 = ab, baL1 = ba;
    run("thermo_popcnt", D * NT / 8, [&] { mnn<int>(N, (int)m, T, [&](int i, int j) { return d_pop(qt.data() + (size_t)i * TW, dbt.data() + (size_t)j * TW); }, ab.data(), ba.data()); });
    if (ab != abL1 || ba != baL1) { fprintf(stderr, "VERIFY FAILED: thermometer popcount != byte L1 (K=%zu)\n", K); return 4; }
    run("thermo_avx2", D * NT / 8, [&] { mnn<int>(N, (int)m, T, [&](int i, int j) { return d_pop_avx2(qt.data() + (size_t)i * TW, dbt.data() + (size_t)j * TW); }, ab.data(), ba.data()); });
    if (ab != abL1 || ba != baL1) { fprintf(stderr, "VERIFY FAILED: thermometer AVX2 != byte L1 (K=%zu)\n", K); return 4; }
    fprintf(stderr, "K=%zu verify OK: thermometer (scalar and AVX2) MNN == byte L1 MNN\n", K);
  }
  fclose(fo); return 0;
}
