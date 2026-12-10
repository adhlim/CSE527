// dmatch: encode local descriptors with fixed per-dimension quantile edges and
// find exact mutual nearest neighbours between two descriptor sets.
//
//   dmatch --edges E.f32 --dim D --a A.f32 --b B.f32 [--mode byte|thermo] [--out matches.csv]
//          [--threads N] [--reps R]
//
// A.f32, B.f32: raw little-endian float32, N x D, row-major (L2-normalised descriptors).
// E.f32: raw float32, L x D with L = (number of edges per dimension), row k holds edge k
//        (for the 8-level code L = 7; numpy: bins_8.T, i.e. shape (7, D)).
// Code of one value: bin = number of edges strictly below it (x > edge), 0..L.
//   byte   : one byte per dimension (the bin index), distance = L1 on bins.
//   thermo : L bits per dimension (bit k set if bin > k), distance = Hamming
//            (== L1 on bins; computed with XOR + popcount).
// Matching is exact: a pair (i, j) is kept if j is the nearest B entry of A[i] and
// i is the nearest A entry of B[j]; ties go to the smallest index.
// Output: "i,j,distance" per line, sorted by i.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif

static bool read_f32(const char* path, std::vector<float>& v) {
  FILE* f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path); return false; }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  if (n % 4) { fprintf(stderr, "%s: size is not a multiple of 4\n", path); fclose(f); return false; }
  v.resize(n / 4); size_t r = n ? fread(v.data(), 4, v.size(), f) : 0; fclose(f);
  if (r != v.size()) { fprintf(stderr, "%s: short read\n", path); return false; }
  return true;
}

struct Codes {                    // both representations of one descriptor set
  size_t n = 0; int D = 0, L = 0, words = 0;
  std::vector<uint8_t> bins;      // n x Dpad (padded with zeros to a multiple of 32)
  std::vector<uint64_t> bits;     // n x words
  int Dpad = 0;
};

static void encode(const float* x, size_t n, int D, int L, const float* edges, Codes& c) {
  c.n = n; c.D = D; c.L = L; c.Dpad = (D + 31) / 32 * 32;
  c.words = (D * L + 63) / 64;
  c.bins.assign(n * c.Dpad, 0); c.bits.assign(n * c.words, 0);
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < (long long)n; i++) {
    uint8_t* b = &c.bins[i * c.Dpad]; uint64_t* w = &c.bits[i * c.words];
    for (int d = 0; d < D; d++) {
      int cnt = 0; const float v = x[i * D + d];
      for (int k = 0; k < L; k++) cnt += v > edges[(size_t)k * D + d];
      b[d] = (uint8_t)cnt;
      for (int k = 0; k < cnt; k++) { int bit = d * L + k; w[bit >> 6] |= 1ULL << (bit & 63); }
    }
  }
}

static inline uint32_t l1_bytes(const uint8_t* a, const uint8_t* b, int Dpad) {
#ifdef __AVX2__
  __m256i acc = _mm256_setzero_si256();
  for (int d = 0; d < Dpad; d += 32)
    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_loadu_si256((const __m256i*)(a + d)), _mm256_loadu_si256((const __m256i*)(b + d))));
  uint64_t t[4]; _mm256_storeu_si256((__m256i*)t, acc); return (uint32_t)(t[0] + t[1] + t[2] + t[3]);
#else
  uint32_t s = 0; for (int d = 0; d < Dpad; d++) s += a[d] > b[d] ? a[d] - b[d] : b[d] - a[d]; return s;
#endif
}
static inline uint32_t hamming(const uint64_t* a, const uint64_t* b, int words) {
  uint32_t s = 0; for (int w = 0; w < words; w++) s += (uint32_t)__builtin_popcountll(a[w] ^ b[w]); return s;
}

// best[i] = (distance, index) of the nearest column for each row; ties -> smallest index
static void nearest(const Codes& q, const Codes& db, bool thermo, std::vector<uint32_t>& bd, std::vector<uint32_t>& bi) {
  bd.assign(q.n, UINT32_MAX); bi.assign(q.n, 0);
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < (long long)q.n; i++) {
    uint32_t best = UINT32_MAX, arg = 0;
    for (size_t j = 0; j < db.n; j++) {
      uint32_t d = thermo ? hamming(&q.bits[i * q.words], &db.bits[j * db.words], q.words)
                          : l1_bytes(&q.bins[i * q.Dpad], &db.bins[j * db.Dpad], q.Dpad);
      if (d < best) { best = d; arg = (uint32_t)j; }
    }
    bd[i] = best; bi[i] = arg;
  }
}

int main(int argc, char** argv) {
  std::string edges_p, a_p, b_p, out_p, mode = "byte"; int D = 0, threads = 0, reps = 1;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i]; auto val = [&]() -> const char* { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(2); } return argv[++i]; };
    if (k == "--edges") edges_p = val(); else if (k == "--dim") D = atoi(val()); else if (k == "--a") a_p = val(); else if (k == "--b") b_p = val();
    else if (k == "--out") out_p = val(); else if (k == "--mode") mode = val(); else if (k == "--threads") threads = atoi(val()); else if (k == "--reps") reps = atoi(val());
    else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
  }
  if (edges_p.empty() || a_p.empty() || b_p.empty() || D <= 0 || (mode != "byte" && mode != "thermo")) {
    fprintf(stderr, "usage: dmatch --edges E.f32 --dim D --a A.f32 --b B.f32 [--mode byte|thermo] [--out matches.csv] [--threads N] [--reps R]\n"); return 2; }
#ifdef _OPENMP
  if (threads > 0) omp_set_num_threads(threads);
#endif
  (void)threads;
  std::vector<float> E, A, B;
  if (!read_f32(edges_p.c_str(), E) || !read_f32(a_p.c_str(), A) || !read_f32(b_p.c_str(), B)) return 1;
  if (E.size() % D || A.size() % D || B.size() % D) { fprintf(stderr, "file sizes do not match --dim %d\n", D); return 1; }
  int L = (int)(E.size() / D); size_t na = A.size() / D, nb = B.size() / D;
  if (L < 1 || L > 15) { fprintf(stderr, "unsupported number of edges %d\n", L); return 1; }
  const bool thermo = mode == "thermo";
  Codes ca, cb; std::vector<uint32_t> ad, ai, bd, bi; std::vector<double> t_enc, t_match;
  for (int r = 0; r < reps; r++) {
    auto t0 = std::chrono::steady_clock::now();
    encode(A.data(), na, D, L, E.data(), ca); encode(B.data(), nb, D, L, E.data(), cb);
    auto t1 = std::chrono::steady_clock::now();
    nearest(ca, cb, thermo, ad, ai); nearest(cb, ca, thermo, bd, bi);
    auto t2 = std::chrono::steady_clock::now();
    t_enc.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count()); t_match.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
  }
  std::vector<std::pair<uint32_t, uint32_t>> m;
  for (size_t i = 0; i < na; i++) if (nb && bi[ai[i]] == i) m.push_back({(uint32_t)i, ai[i]});
  FILE* o = out_p.empty() ? stdout : fopen(out_p.c_str(), "w"); if (!o) { fprintf(stderr, "cannot write %s\n", out_p.c_str()); return 1; }
  for (auto& p : m) fprintf(o, "%u,%u,%u\n", p.first, p.second, ad[p.first]);
  if (o != stdout) fclose(o);
  std::sort(t_enc.begin(), t_enc.end()); std::sort(t_match.begin(), t_match.end());
  fprintf(stderr, "mode=%s D=%d edges=%d A=%zu B=%zu mutual=%zu encode_ms=%.2f match_ms=%.2f (median of %d)\n", mode.c_str(), D, L, na, nb, m.size(), t_enc[reps / 2], t_match[reps / 2], reps);
  return 0;
}
