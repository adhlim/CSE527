// Exact mutual-NN with Multi-Index Hashing over 8-bin codes (L1 on bin indices == Hamming on 7-bit thermometer code).
// Index: 8 tables, each over 8 dims x 3 bits = 24-bit key. Exact query->DB NN via pigeonhole radius growth; mutual check against the 1000 queries.
// usage: mih DATA_DIR K THREADS REPS     (DATA_DIR has query_unique.f32 pool_unique.f32 and ../native/data/et.f32)
#include "../native/kernels.inc"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

template <class T> static std::vector<T> readbin(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<T> v(n / sizeof(T)); if (fread(v.data(), 1, n, f) != (size_t)n) exit(2); fclose(f); return v;
}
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
  if (argc < 5) { fprintf(stderr, "usage: %s DATA K THREADS REPS\n", argv[0]); return 1; }
  std::string D = argv[1]; size_t K = atol(argv[2]); int T = atoi(argv[3]), reps = atoi(argv[4]);
  auto query = readbin<float>(D + "/query_unique.f32"); auto pool = readbin<float>(D + "/pool_unique.f32");
  auto et = readbin<float>(D + "/../native/data/et.f32");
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
