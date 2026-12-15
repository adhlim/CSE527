// Standalone native matching-speed benchmark (no Python). One query image (1000 XFeat descriptors) vs K images.
// Exact MNN, same kernels as experiments/2026-11-08_fair_speed (kernels.inc is copied verbatim from speed_kernels.py).
// usage: bench_native DATA_DIR OUT.csv THREADS REPS KS(comma list) [FLOAT_LIMIT_BYTES]
#include "kernels.inc"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>
#include <sstream>

template <class T> static std::vector<T> readbin(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<T> v(n / sizeof(T)); if (fread(v.data(), 1, n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", p.c_str()); exit(2); } fclose(f); return v;
}
template <class T> static std::vector<T> tile_to(const std::vector<T>& a, size_t rows, size_t m) {  // 64 elems per row
  std::vector<T> o(m * 64);
  for (size_t i = 0; i < m; i++) memcpy(&o[i * 64], &a[(i % rows) * 64], 64 * sizeof(T));
  return o;
}
static int count_mutual(const std::vector<int>& ab, const std::vector<int>& ba) {
  int c = 0; for (size_t i = 0; i < ab.size(); i++) c += (ba[ab[i]] == (int)i); return c;
}
struct Stat { double med, mn, iqr; };
template <class F> static Stat bench(F fn, int reps, int warm) {
  for (int i = 0; i < warm; i++) fn();
  std::vector<double> v;
  for (int i = 0; i < reps; i++) { auto s = std::chrono::steady_clock::now(); fn();
    v.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count()); }
  std::sort(v.begin(), v.end()); size_t n = v.size();
  return {v[n / 2], v[0], v[(3 * (n - 1)) / 4] - v[(n - 1) / 4]};
}
int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s DATA OUT.csv THREADS REPS KS [FLOAT_LIMIT]\n", argv[0]); return 1; }
  std::string D = argv[1]; const char* out = argv[2]; int T = atoi(argv[3]), reps = atoi(argv[4]);
  double flimit = argc > 6 ? atof(argv[6]) : 3.5e9;
  if (!has_avx2()) { fprintf(stderr, "AVX2+FMA required\n"); return 3; }
  auto query = readbin<float>(D + "/query.f32"); auto pool = readbin<float>(D + "/pool.f32");
  auto et = readbin<float>(D + "/et.f32"); float inv = readbin<float>(D + "/inv_scale.f32")[0];
  const int N = 1000; size_t pool_rows = pool.size() / 64, real_images = pool_rows / 1000;
  std::vector<uint8_t> qb(N * 64), poolb(pool_rows * 64); std::vector<int8_t> q8(N * 64), pool8(pool_rows * 64);
  encode_bins(query.data(), et.data(), N, 8, qb.data()); encode_bins(pool.data(), et.data(), (int)pool_rows, 8, poolb.data());
  encode_int8(query.data(), inv, N, q8.data()); encode_int8(pool.data(), inv, (int)pool_rows, pool8.data());
  // ---- correctness: byte L1 MNN vs scalar reference on K=1 (exact, ties -> smallest index) ----
  { int m = 1000; std::vector<int> ab(N), ba(m), rab(N), rba(m);
    mnn_l1(qb.data(), poolb.data(), N, m, T, ab.data(), ba.data());
    std::vector<int> best(m, 1 << 30), bi(m, N);
    for (int i = 0; i < N; i++) { int b = 1 << 30, bj = 0;
      for (int j = 0; j < m; j++) { int d = 0; for (int k = 0; k < 64; k++) d += abs((int)qb[i * 64 + k] - (int)poolb[j * 64 + k]);
        if (d < b) { b = d; bj = j; } if (d < best[j]) { best[j] = d; bi[j] = i; } }
      rab[i] = bj; }
    rba = bi;
    if (ab != rab || ba != rba) { fprintf(stderr, "VERIFY FAILED: byte L1 differs from scalar reference\n"); return 4; }
    fprintf(stderr, "verify OK: byte L1 MNN == scalar reference (K=1, %d mutual)\n", count_mutual(ab, ba)); }
  FILE* fo = fopen(out, "a"); if (!fo) { fprintf(stderr, "cannot write %s\n", out); return 5; }
  if (ftell(fo) == 0) fprintf(fo, "images,db_descriptors,tiled,method,threads,db_MB,median_ms,min_ms,iqr_ms,mutual\n");
  std::stringstream ss(argv[5]); std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t K = atol(tok.c_str()), m = K * 1000; int tiled = K > real_images;
    auto dbb = tile_to(poolb, pool_rows, m); auto db8 = tile_to(pool8, pool_rows, m);
    std::vector<float> db; bool havef = m * 256.0 <= flimit; if (havef) db = tile_to(pool, pool_rows, m);
    std::vector<int> ab(N), ba(m);
    int warm = (K >= 5000) ? 0 : 1;
    auto run = [&](const char* name, double mb, auto fn) {
      Stat s = bench([&] { fn(); }, reps, warm); fn(); int mu = count_mutual(ab, ba);
      fprintf(fo, "%zu,%zu,%d,%s,%d,%.1f,%.2f,%.2f,%.2f,%d\n", K, m, tiled, name, T, mb, s.med, s.mn, s.iqr, mu); fflush(fo);
      fprintf(stderr, "K=%zu %-16s %10.2f ms (min %.2f, iqr %.2f) mutual=%d\n", K, name, s.med, s.mn, s.iqr, mu); };
    if (havef) run("float_cpp_fused", m * 256 / 1e6, [&] { mnn_float(query.data(), db.data(), N, (int)m, T, ab.data(), ba.data()); });
    else fprintf(stderr, "K=%zu float skipped (needs %.2f GB > limit)\n", K, m * 256 / 1e9);
    run("byte8_L1", m * 64 / 1e6, [&] { mnn_l1(qb.data(), dbb.data(), N, (int)m, T, ab.data(), ba.data()); });
    run("byte8_L2", m * 64 / 1e6, [&] { mnn_l2(qb.data(), dbb.data(), N, (int)m, T, ab.data(), ba.data()); });
    run("int8_dot", m * 64 / 1e6, [&] { mnn_dot8(q8.data(), db8.data(), N, (int)m, T, ab.data(), ba.data()); });
  }
  fclose(fo); return 0;
}
