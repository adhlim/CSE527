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
