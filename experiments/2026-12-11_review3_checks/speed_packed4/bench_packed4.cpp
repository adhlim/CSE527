// POST-HOC (report3 review, 2026-12-11). Speed of the 32-byte code whose accuracy is reported (packed 4-bit, percentile
// thresholds, index-L2), in the same harness as 2026-12-06_unified_speed/bench_all.cpp (same mnn loop, timer, thread layout,
// tiling and repetition rule). XFeat 64-D only. Arms:
//   float_fused : float32 cosine, FMA                                  (anchor: equals Table III float)
//   byte8_L1    : 8-level index, one byte per dimension, |a-b|          (anchor: equals Table III byte L1)
//   byte16_L2   : 16-level index, one byte per dimension (64 B), sum (a-b)^2
//   packed4_L2  : 16-level index, two per byte (32 B), sum (a-b)^2  -> must give the same matches as byte16_L2
// Timer: matching only (both directions in one pass). Encoding, file reading and database tiling are outside the timer.
// usage: bench_packed4 DATA_DIR ET16 OUT.csv THREADS REPS KS [FLOAT_LIMIT_BYTES]
//   DATA_DIR: query.f32, pool.f32, et.f32 of the unified benchmark (8-level edges); ET16: 15 x 64 percentile edges [k*64+d]
#include "_common.inc"

static constexpr int D = 64;
static inline float d_float(const float* a, const float* b) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  for (int k = 0; k < D; k += 16) { s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), s0); s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), s1); }
  s0 = _mm256_add_ps(s0, s1); __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1)); h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h);
  return -_mm_cvtss_f32(h);
}
static inline int hsum32(__m256i v) { __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s); return _mm_cvtsi128_si32(s); }
static inline int d_l1(const uint8_t* a, const uint8_t* b) {
  __m256i z = _mm256_setzero_si256(), acc = z;
  for (int k = 0; k < D; k += 32) { __m256i x = _mm256_loadu_si256((const __m256i*)(a + k)), y = _mm256_loadu_si256((const __m256i*)(b + k));
    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_sub_epi8(_mm256_max_epu8(x, y), _mm256_min_epu8(x, y)), z)); }
  __m128i s = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1)); return (int)(_mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1));
}
// squared differences of u8 values <= 15: |x-y| <= 15, maddubs(d, d) gives pair sums <= 450 in int16, madd with 1 -> int32
static inline __m256i sq_u8(__m256i x, __m256i y) {
  __m256i d = _mm256_sub_epi8(_mm256_max_epu8(x, y), _mm256_min_epu8(x, y));
  return _mm256_madd_epi16(_mm256_maddubs_epi16(d, d), _mm256_set1_epi16(1));
}
static inline int d_l2_byte(const uint8_t* a, const uint8_t* b) {
  __m256i acc = _mm256_setzero_si256();
  for (int k = 0; k < D; k += 32) acc = _mm256_add_epi32(acc, sq_u8(_mm256_loadu_si256((const __m256i*)(a + k)), _mm256_loadu_si256((const __m256i*)(b + k))));
  return hsum32(acc);
}
static inline int d_l2_packed(const uint8_t* a, const uint8_t* b) {   // 32 bytes = 64 nibbles
  const __m256i m = _mm256_set1_epi8(0x0f);
  __m256i x = _mm256_loadu_si256((const __m256i*)a), y = _mm256_loadu_si256((const __m256i*)b);
  __m256i lo = sq_u8(_mm256_and_si256(x, m), _mm256_and_si256(y, m));
  __m256i hi = sq_u8(_mm256_and_si256(_mm256_srli_epi16(x, 4), m), _mm256_and_si256(_mm256_srli_epi16(y, 4), m));
  return hsum32(_mm256_add_epi32(lo, hi));
}
static void encode(const float* x, const float* e, int ne, size_t n, uint8_t* idx) {
  for (size_t i = 0; i < n; i++) for (int d = 0; d < D; d++) { int c = 0; for (int k = 0; k < ne; k++) c += x[i * D + d] > e[k * D + d]; idx[i * D + d] = (uint8_t)c; }
}
static void pack(const uint8_t* idx, size_t n, uint8_t* p) {   // byte b of a row: dim 2b in the low nibble, dim 2b+1 in the high nibble
  for (size_t i = 0; i < n; i++) for (int b = 0; b < D / 2; b++) p[i * (D / 2) + b] = (uint8_t)(idx[i * D + 2 * b] | (idx[i * D + 2 * b + 1] << 4));
}

int main(int argc, char** argv) {
  if (argc < 7) { fprintf(stderr, "usage: %s DATA_DIR ET16 OUT.csv THREADS REPS KS [FLOAT_LIMIT]\n", argv[0]); return 1; }
  std::string DIR = argv[1]; const char* out = argv[3]; int T = atoi(argv[4]), reps_arg = atoi(argv[5]); double flimit = argc > 7 ? atof(argv[7]) : 3.0e9;
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) { fprintf(stderr, "AVX2+FMA required\n"); return 3; }
  auto query = readbin<float>(DIR + "/query.f32"), pool = readbin<float>(DIR + "/pool.f32"), e8 = readbin<float>(DIR + "/et.f32"), e16 = readbin<float>(argv[2]);
  const int N = 1000; size_t prow = pool.size() / D, real_images = prow / 1000;
  if (query.size() != (size_t)N * D || e8.size() != 7 * D || e16.size() != 15 * D) { fprintf(stderr, "bad data sizes\n"); return 6; }
  std::vector<uint8_t> q8(N * D), p8(prow * D), q16(N * D), p16(prow * D), qp(N * D / 2), pp(prow * D / 2);
  encode(query.data(), e8.data(), 7, N, q8.data()); encode(pool.data(), e8.data(), 7, prow, p8.data());
  encode(query.data(), e16.data(), 15, N, q16.data()); encode(pool.data(), e16.data(), 15, prow, p16.data());
  pack(q16.data(), N, qp.data()); pack(p16.data(), prow, pp.data());
  { // K=1: byte16_L2 against a scalar reference, and packed == unpacked distance on every pair
    int m = 1000; std::vector<int> ab(N), ba(m), rab(N), rba(m, N); std::vector<int> best(m, 1 << 30); long bad = 0;
    mnn<int>(N, m, T, [&](int i, int j) { return d_l2_byte(q16.data() + (size_t)i * D, p16.data() + (size_t)j * D); }, ab.data(), ba.data());
    for (int i = 0; i < N; i++) { int b = 1 << 30, bj = 0;
      for (int j = 0; j < m; j++) { int d = 0; for (int k = 0; k < D; k++) { int t = (int)q16[i * D + k] - (int)p16[(size_t)j * D + k]; d += t * t; }
        bad += d != d_l2_packed(qp.data() + (size_t)i * D / 2, pp.data() + (size_t)j * D / 2);
        if (d < b) { b = d; bj = j; } if (d < best[j]) { best[j] = d; rba[j] = i; } } rab[i] = bj; }
    if (ab != rab || ba != rba || bad) { fprintf(stderr, "VERIFY FAILED: byte16 L2 vs scalar reference (pairs with packed != scalar distance: %ld)\n", bad); return 4; }
    fprintf(stderr, "verify OK: byte16 L2 MNN == scalar reference, packed distance == scalar on all 10^6 pairs (K=1)\n"); }
  FILE* fo = fopen(out, "a"); if (!fo) { fprintf(stderr, "cannot write %s\n", out); return 5; }
  if (ftell(fo) == 0) fprintf(fo, "D,images,db_descriptors,tiled,method,threads,bytes_per_desc,db_MB,median_ms,min_ms,iqr_ms,mutual\n");
  std::stringstream ss(argv[6]); std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t Kimg = atol(tok.c_str()), m = Kimg * 1000; int tiled = Kimg > real_images; int reps = Kimg <= 10 ? std::max(reps_arg, 15) : Kimg <= 100 ? std::max(reps_arg, 7) : reps_arg;
    auto db8 = tile_to(p8, prow, m, D); auto db16 = tile_to(p16, prow, m, D); auto dbp = tile_to(pp, prow, m, D / 2);
    std::vector<float> db; bool havef = m * D * 4.0 <= flimit; if (havef) db = tile_to(pool, prow, m, D);
    std::vector<int> ab(N), ba(m); int warm = (Kimg >= 5000) ? 0 : 1;
    auto run1 = [&](const char* name, int bpd, auto fn) {
      Stat s = bench(fn, reps, warm); fn(); int mu = count_mutual(ab, ba);
      fprintf(fo, "%d,%zu,%zu,%d,%s,%d,%d,%.1f,%.3f,%.3f,%.3f,%d\n", D, Kimg, m, tiled, name, T, bpd, m * (double)bpd / 1e6, s.med, s.mn, s.iqr, mu); fflush(fo);
      fprintf(stderr, "K=%zu %-12s %10.2f ms (min %.2f, iqr %.2f) mutual=%d\n", Kimg, name, s.med, s.mn, s.iqr, mu); };
    if (havef) run1("float_fused", D * 4, [&] { mnn<float>(N, (int)m, T, [&](int i, int j) { return d_float(query.data() + (size_t)i * D, db.data() + (size_t)j * D); }, ab.data(), ba.data()); });
    run1("byte8_L1", D, [&] { mnn<int>(N, (int)m, T, [&](int i, int j) { return d_l1(q8.data() + (size_t)i * D, db8.data() + (size_t)j * D); }, ab.data(), ba.data()); });
    run1("byte16_L2", D, [&] { mnn<int>(N, (int)m, T, [&](int i, int j) { return d_l2_byte(q16.data() + (size_t)i * D, db16.data() + (size_t)j * D); }, ab.data(), ba.data()); });
    std::vector<int> abU = ab, baU = ba;
    run1("packed4_L2", D / 2, [&] { mnn<int>(N, (int)m, T, [&](int i, int j) { return d_l2_packed(qp.data() + (size_t)i * D / 2, dbp.data() + (size_t)j * D / 2); }, ab.data(), ba.data()); });
    if (ab != abU || ba != baU) { fprintf(stderr, "VERIFY FAILED: packed4 != byte16 MNN at K=%zu\n", Kimg); return 4; }
    fprintf(stderr, "K=%zu verify OK: packed4 L2 MNN == byte16 L2 MNN\n", Kimg);
  }
  fclose(fo); return 0;
}
