// Exact multi-index hashing vs brute force on the unified kernels (bench_all.cpp helpers). usage: mih_win DATA_DIR K THREADS REPS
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


// ---- glue: the same kernels as bench_all.cpp (K<64>), under the names mih.cpp used ----
static inline int d_l1(const uint8_t* a, const uint8_t* b) { return K<64>::d_l1(a, b); }
static void encode_bins(const float* x, const float* et, int n, int, uint8_t* out) { std::vector<uint64_t> th((size_t)n * K<64>::TW); K<64>::encode(x, et, n, out, th.data()); }
static void mnn_l1(const uint8_t* a, const uint8_t* b, int n, int m, int t, int* ab, int* ba) { mnn<int>(n, m, t, [&](int i, int j) { return d_l1(a + (size_t)i * 64, b + (size_t)j * 64); }, ab, ba); }
static void mnn_float(const float* a, const float* b, int n, int m, int t, int* ab, int* ba) { mnn<float>(n, m, t, [&](int i, int j) { return K<64>::d_float(a + (size_t)i * 64, b + (size_t)j * 64); }, ab, ba); }
static const int M = 8, DIMS_PER = 8, KEYBITS = 24;
struct Index {
  size_t N; std::vector<uint32_t> off[M], ids[M];
  void build(const uint8_t* db, size_t n) {
    N = n;
    for (int g = 0; g < M; g++) {
      off[g].assign((1u << KEYBITS) + 1, 0); ids[g].resize(n);
      std::vector<uint32_t> keys(n);
      for (size_t i = 0; i < n; i++) { uint32_t k = 0; for (int d = 0; d < DIMS_PER; d++) k |= (uint32_t)db[i * 64 + g * DIMS_PER + d] << (3 * d); keys[i] = k; off[g][k + 1]++; }
      for (size_t k = 0; k < (1u << KEYBITS); k++) off[g][k + 1] += off[g][k];
      std::vector<uint32_t> pos(off[g].begin(), off[g].end() - 1);
      for (size_t i = 0; i < n; i++) ids[g][pos[keys[i]]++] = (uint32_t)i;
    }
  }
};
struct QStat { long cand = 0, probes = 0; int radius = 0; };
// enumerate all keys with sum |v_k - c_k| == rem over dims dim..7 (bins 0..7)
template <class F> static void shell(const int* c, const int* maxrest, int dim, int rem, uint32_t key, F& visit) {
  if (dim == DIMS_PER) { if (rem == 0) visit(key); return; }
  if (rem > maxrest[dim]) return;
  int lo = std::max(-c[dim], -rem), hi = std::min(7 - c[dim], rem);
  for (int dl = lo; dl <= hi; dl++) { int a = dl < 0 ? -dl : dl; shell(c, maxrest, dim + 1, rem - a, key | ((uint32_t)(c[dim] + dl) << (3 * dim)), visit); }
}
static void nn_search(const Index& ix, const uint8_t* db, const uint8_t* q, uint32_t qid, std::vector<uint32_t>& stamp, int& bj, int& bd, QStat& st) {
  int best = 1 << 30, bestj = -1; int cs[M][DIMS_PER], mr[M][DIMS_PER + 1];
  for (int g = 0; g < M; g++) { for (int d = 0; d < DIMS_PER; d++) cs[g][d] = q[g * DIMS_PER + d];
    mr[g][DIMS_PER] = 0; for (int d = DIMS_PER - 1; d >= 0; d--) mr[g][d] = mr[g][d + 1] + std::max(cs[g][d], 7 - cs[g][d]); }
  for (int s = 0; s <= 7 * DIMS_PER; s++) {
    for (int g = 0; g < M; g++) {
      auto visit = [&](uint32_t key) { st.probes++;
        for (uint32_t p = ix.off[g][key]; p < ix.off[g][key + 1]; p++) { uint32_t id = ix.ids[g][p];
          if (stamp[id] == qid) continue; stamp[id] = qid; st.cand++;
          int d = d_l1(q, db + (size_t)id * 64);
          if (d < best || (d == best && (int)id < bestj)) { best = d; bestj = (int)id; } } };
      shell(cs[g], mr[g], 0, s, 0, visit);
    }
    st.radius = s;
    if (best <= M * (s + 1) - 1) break;     // every item with distance <= best has a substring within Hamming s
  }
  bj = bestj; bd = best;
}
int main(int argc, char** argv) {
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("popcnt")) { fprintf(stderr, "AVX2+FMA+POPCNT required\n"); return 3; }
  if (argc < 5) { fprintf(stderr, "usage: %s DATA K THREADS REPS\n", argv[0]); return 1; }
  std::string D = argv[1]; size_t K = atol(argv[2]); int T = atoi(argv[3]), reps = atoi(argv[4]);
  auto query = readbin<float>(D + "/query.f32"); auto pool = readbin<float>(D + "/pool.f32");
  auto et = readbin<float>(D + "/et.f32");
  const int N = 1000; size_t prow = pool.size() / 64, m = K * 1000;
  std::vector<uint8_t> qb(N * 64), pb(prow * 64); encode_bins(query.data(), et.data(), N, 8, qb.data()); encode_bins(pool.data(), et.data(), (int)prow, 8, pb.data());
  std::vector<uint8_t> dbb(m * 64); for (size_t i = 0; i < m; i++) memcpy(&dbb[i * 64], &pb[(i % prow) * 64], 64);
  std::vector<float> dbf; { dbf.resize(m * 64); for (size_t i = 0; i < m; i++) memcpy(&dbf[i * 64], &pool[(i % prow) * 64], 64 * 4); }
  auto tic = [] { return std::chrono::steady_clock::now(); };
  auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  auto t0 = tic(); Index ix; ix.build(dbb.data(), m); double build_ms = ms(t0, tic());
  // ---- brute-force reference (byte L1) ----
  std::vector<int> ab(N), ba(m); mnn_l1(qb.data(), dbb.data(), N, (int)m, T, ab.data(), ba.data());
  // ---- MIH exact MNN ----
  std::vector<int> mj(N), md(N); std::vector<QStat> st(N);
  auto run_mih = [&](std::vector<int>& mutual_i, std::vector<int>& mutual_j) {
    #pragma omp parallel num_threads(T)
    { std::vector<uint32_t> stamp(m, 0);
      #pragma omp for schedule(dynamic, 8)
      for (int i = 0; i < N; i++) { st[i] = QStat(); nn_search(ix, dbb.data(), &qb[(size_t)i * 64], (uint32_t)(i + 1), stamp, mj[i], md[i], st[i]); } }
    mutual_i.clear(); mutual_j.clear();
    #pragma omp parallel for num_threads(T) schedule(static)
    for (int i = 0; i < N; i++) {
      int j = mj[i]; int bestk = 0, bd2 = 1 << 30;
      for (int k = 0; k < N; k++) { int d = d_l1(&qb[(size_t)k * 64], &dbb[(size_t)j * 64]); if (d < bd2) { bd2 = d; bestk = k; } }
      if (bestk == i) {
        #pragma omp critical
        { mutual_i.push_back(i); mutual_j.push_back(j); } } }
  };
  std::vector<int> mi, mjv; run_mih(mi, mjv);
  // verify against brute force
  int bad = 0; for (int i = 0; i < N; i++) if (mj[i] != ab[i]) bad++;
  std::vector<std::pair<int,int>> a, b; for (size_t k = 0; k < mi.size(); k++) a.push_back({mi[k], mjv[k]});
  for (int i = 0; i < N; i++) if (ba[ab[i]] == i) b.push_back({i, ab[i]}); std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
  fprintf(stderr, "verify: row-argmin mismatches=%d, mutual sets equal=%s (%zu vs %zu)\n", bad, a == b ? "yes" : "NO", a.size(), b.size());
  // ---- timing ----
  auto med = [&](auto fn) { fn(); std::vector<double> v; for (int r = 0; r < reps; r++) { auto s = tic(); fn(); v.push_back(ms(s, tic())); } std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  std::vector<int> fa(N), fb(m);
  double t_f = med([&] { mnn_float(query.data(), dbf.data(), N, (int)m, T, fa.data(), fb.data()); });
  double t_b = med([&] { mnn_l1(qb.data(), dbb.data(), N, (int)m, T, ab.data(), ba.data()); });
  double t_m = med([&] { std::vector<int> x, y; run_mih(x, y); });
  std::vector<long> cands(N), rad(N); for (int i = 0; i < N; i++) { cands[i] = st[i].cand; rad[i] = st[i].radius; }
  std::sort(cands.begin(), cands.end()); std::sort(rad.begin(), rad.end()); long tot = 0, probes = 0; for (auto& s : st) { tot += s.cand; probes += s.probes; }
  printf("K=%zu db=%zu threads=%d | float %.1f ms | byteL1 brute %.1f ms | MIH exact %.1f ms | MIH vs float x%.1f, vs byteL1 x%.1f\n", K, m, T, t_f, t_b, t_m, t_f / t_m, t_b / t_m);
  printf("  index build %.0f ms, index mem %.0f MB | avg candidates/query %.0f (%.2f%% of DB), probes/query %.0f | radius p50=%ld p90=%ld max=%ld | cand p50=%ld p90=%ld max=%ld\n",
         build_ms, (double)(M * ((1u << KEYBITS) + 1) * 4.0 + M * m * 4.0) / 1e6, (double)tot / N, 100.0 * tot / N / m, (double)probes / N, rad[N / 2], rad[N * 9 / 10], rad[N - 1], cands[N / 2], cands[N * 9 / 10], cands[N - 1]);
  return 0;
}
