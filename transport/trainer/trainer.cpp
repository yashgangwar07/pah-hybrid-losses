/*
Fast trainer for the networks of the paper: a fully connected network with rectified linear units, dropout, and a
softplus output divided by its sum, trained with Adam on any of the losses in one(). One thread per process.

Needs a processor with AVX-512 (AMX-BF16 is used when bf16=1) and Intel MKL. Build with build.sh.
Arguments are key=value pairs; jobs.txt lists the ones used for every network of the paper.

  data        input file written by make_input.py
  out         stem of the output files: .hist, .snapE (test predictions after epoch E), .pred (validation, then test), .meta
  loss, q     emd (Wasserstein-1), cdfp with q=2 (squared transport), sob with q=s (rates mu_k^s), w2, tv, mse, kl, jsd, ...
  loss2, mix  second loss and its share: (1-mix)*loss + mix*loss2
  switch      epoch up to which loss2 alone is used before loss takes over; scale2 is its factor
  scale       constant factor of the loss
  seed, epochs, patience, batch, lr, l2scale, hid, drop, l2, snap, bf16, frac
*/

#include <immintrin.h>
#include <mkl.h>
#include <sys/mman.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
using std::string;
using std::vector;
typedef std::mt19937_64 Rng;
static bool USE_BF = false;
struct XS {
  uint64_t s[4];
  static uint64_t sm(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  XS(uint64_t seed) {
    for (int i = 0; i < 4; i++) s[i] = sm(seed);
  }
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  uint64_t next() {
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return r;
  }
  float uf() { return (next() >> 40) * (1.0f / 16777216.0f); }
};
struct Csr {
  int n;
  vector<int> ptr, idx;
  vector<float> val;
  int din = 0;
};
struct Set {
  Csr X;
  vector<float> Y;
};
static void rd(FILE* f, void* p, size_t n) {
  if (fread(p, 1, n, f) != n) {
    fprintf(stderr, "read error\n");
    exit(1);
  }
}
static Set load(FILE* f, int dout, int din) {
  Set s;
  int n, nnz;
  rd(f, &n, 4);
  rd(f, &nnz, 4);
  s.X.n = n;
  s.X.din = din;
  if (nnz < 0) {
    s.X.val.resize((size_t)n * din);
    rd(f, s.X.val.data(), 4L * n * din);
    s.Y.resize((size_t)n * dout);
    rd(f, s.Y.data(), 4L * n * dout);
    return s;
  }
  s.X.ptr.resize(n + 1);
  s.X.idx.resize(nnz);
  rd(f, s.X.ptr.data(), 4L * (n + 1));
  rd(f, s.X.idx.data(), 4L * nnz);
  s.Y.resize((size_t)n * dout);
  rd(f, s.Y.data(), 4L * n * dout);
  return s;
}
static void* hal(size_t b) {
  size_t A = b > (1u << 20) ? (size_t)2 << 20 : 64;
  b = (b + A - 1) / A * A;
  void* p = aligned_alloc(A, b);
  if (A > 64) madvise(p, b, MADV_HUGEPAGE);
  memset(p, 0, b);
  return p;
}
static float* al(size_t n) { return (float*)hal(4 * n + 64); }
static MKL_BF16* alb(size_t n) { return (MKL_BF16*)hal(2 * n + 64); }
struct VR {
  __m512i a, b;
  VR(uint64_t seed) {
    uint64_t x = seed;
    alignas(64) uint64_t s[8], t[8];
    for (int i = 0; i < 8; i++) s[i] = XS::sm(x);
    for (int i = 0; i < 8; i++) t[i] = XS::sm(x);
    a = _mm512_load_si512(s);
    b = _mm512_load_si512(t);
  }
  inline __m512i next() {
    __m512i r = _mm512_add_epi64(a, b), c = _mm512_xor_si512(a, b);
    a = _mm512_xor_si512(_mm512_xor_si512(_mm512_rol_epi64(a, 24), c), _mm512_slli_epi64(c, 16));
    b = _mm512_rol_epi64(c, 37);
    return r;
  }
};
static void cvt(const float* s, MKL_BF16* t, long n) {
  long i = 0;
  for (; i + 32 <= n; i += 32) {
    __m512bh v = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(s + i + 16), _mm512_loadu_ps(s + i));
    _mm512_storeu_si512((void*)(t + i), (__m512i)v);
  }
  for (; i < n; i++) {
    __m128bh q = _mm256_cvtneps_pbh(_mm256_set1_ps(s[i]));
    t[i] = ((unsigned short*)&q)[0];
  }
}
struct Mat {
  float *w, *m, *v, *g;
  MKL_BF16* bw;
  int r, c;
  size_t n;
  float l2;
};
struct Net {
  vector<int> d;
  vector<Mat> W, B;
};
static Mat mk(int r, int c, float l2) {
  Mat a;
  a.r = r;
  a.c = c;
  a.n = (size_t)r * c;
  a.l2 = l2;
  a.w = al(a.n);
  a.m = al(a.n);
  a.v = al(a.n);
  a.g = al(a.n);
  a.bw = nullptr;
  if (USE_BF && r > 1) a.bw = alb(a.n);
  return a;
}
static void adamrow(Mat& a, size_t off, int n, const float* g0, double at) {
  const float b1 = .9f, b2 = .999f, eps = 1e-7f;
  __m512 vb1 = _mm512_set1_ps(b1), v1 = _mm512_set1_ps(1 - b1), vb2 = _mm512_set1_ps(b2), v2 = _mm512_set1_ps(1 - b2),
         va = _mm512_set1_ps((float)at), ve = _mm512_set1_ps(eps), vl = _mm512_set1_ps(2 * a.l2);
  int i = 0;
  float *W = a.w + off, *M = a.m + off, *V = a.v + off;
  for (; i + 16 <= n; i += 16) {
    __m512 w = _mm512_loadu_ps(W + i), g = g0 ? _mm512_fmadd_ps(vl, w, _mm512_loadu_ps(g0 + i)) : _mm512_mul_ps(vl, w);
    __m512 m = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(M + i), _mm512_mul_ps(v1, g)),
           v = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(V + i), _mm512_mul_ps(v2, _mm512_mul_ps(g, g)));
    _mm512_storeu_ps(M + i, m);
    _mm512_storeu_ps(V + i, v);
    _mm512_storeu_ps(W + i, _mm512_fnmadd_ps(va, _mm512_div_ps(m, _mm512_add_ps(_mm512_sqrt_ps(v), ve)), w));
  }
  for (; i < n; i++) {
    float g = (g0 ? g0[i] : 0) + 2 * a.l2 * W[i];
    M[i] = b1 * M[i] + (1 - b1) * g;
    V[i] = b2 * V[i] + (1 - b2) * g * g;
    W[i] -= (float)at * M[i] / (std::sqrt(V[i]) + eps);
  }
}
static void adam(Mat& a, float lr, int t) {
  const float b1 = .9f, b2 = .999f, eps = 1e-7f;
  double at = lr * std::sqrt(1 - std::pow(0.999, t)) / (1 - std::pow(0.9, t));
  __m512 vb1 = _mm512_set1_ps(b1), v1 = _mm512_set1_ps(1 - b1), vb2 = _mm512_set1_ps(b2), v2 = _mm512_set1_ps(1 - b2),
         va = _mm512_set1_ps((float)at), ve = _mm512_set1_ps(eps), vl = _mm512_set1_ps(2 * a.l2);
  size_t i = 0;
  for (; i + 16 <= a.n; i += 16) {
    __m512 w = _mm512_load_ps(a.w + i), g = _mm512_fmadd_ps(vl, w, _mm512_load_ps(a.g + i));
    __m512 m = _mm512_fmadd_ps(vb1, _mm512_load_ps(a.m + i), _mm512_mul_ps(v1, g)),
           v = _mm512_fmadd_ps(vb2, _mm512_load_ps(a.v + i), _mm512_mul_ps(v2, _mm512_mul_ps(g, g)));
    _mm512_store_ps(a.m + i, m);
    _mm512_store_ps(a.v + i, v);
    _mm512_store_ps(a.w + i, _mm512_fnmadd_ps(va, _mm512_div_ps(m, _mm512_add_ps(_mm512_sqrt_ps(v), ve)), w));
  }
  for (; i < a.n; i++) {
    float g = a.g[i] + 2 * a.l2 * a.w[i];
    a.m[i] = b1 * a.m[i] + (1 - b1) * g;
    a.v[i] = b2 * a.v[i] + (1 - b2) * g * g;
    a.w[i] -= (float)at * a.m[i] / (std::sqrt(a.v[i]) + eps);
  }
}
struct Loss {
  string name;
  double q = 2;
  double scale = 1;
  double mix = 0;
  string name2;
  double q2 = 2;
  int N;
};
static double one(const string& L, double q, int N, const float* y, const float* p, double* g) {
  double v = 0;
  if (L == "emd") {
    double F = 0;
    vector<double> s(N);
    for (int i = 0; i < N; i++) {
      F += (double)p[i] - y[i];
      v += std::fabs(F);
      s[i] = F > 0 ? 1 : (F < 0 ? -1 : 0);
    }
    double a = 0;
    for (int i = N - 1; i >= 0; i--) {
      a += s[i];
      g[i] = a;
    }
  } else if (L == "cdfp") {
    double F = 0;
    vector<double> s(N);
    for (int i = 0; i < N; i++) {
      F += (double)p[i] - y[i];
      double a = std::fabs(F);
      v += std::pow(a, q);
      s[i] = (a > 0 ? q * std::pow(a, q - 1) : 0) * (F > 0 ? 1 : -1);
    }
    double a = 0;
    for (int i = N - 1; i >= 0; i--) {
      a += s[i];
      g[i] = a;
    }
  } else if (L == "cdf2u") {
    double F = 0;
    vector<double> s(N);
    for (int i = 0; i < N; i++) {
      F += (double)p[i] - y[i];
      v += F * F;
      s[i] = F;
    }
    v = std::sqrt(v + 1e-16);
    double a = 0;
    for (int i = N - 1; i >= 0; i--) {
      a += s[i] / v;
      g[i] = a;
    }
  } else if (L == "w2") {
    vector<double> P(p, p + N), Y(y, y + N);
    double sp = 0, sy = 0;
    for (int i = 0; i < N; i++) {
      sp += P[i];
      sy += Y[i];
    }
    for (int i = 0; i < N; i++) {
      P[i] /= sp;
      Y[i] /= sy;
    }
    int i = 0, j = 0;
    while (j < N - 1 && Y[j] <= 0) j++;
    double a = P[0], b = Y[j];
    auto c = [](int u, int w) {
      double q = u - w;
      return q * q;
    };
    double psi = c(0, j);
    g[0] = 0;
    double cost = 0;
    while (true) {
      double m = std::min(a, b);
      cost += m * c(i, j);
      a -= m;
      b -= m;
      if (a <= b || j == N - 1) {
        if (i == N - 1) break;
        i++;
        a = P[i];
        g[i] = c(i, j) - psi;
      } else {
        int k = j + 1;
        while (k < N && Y[k] <= 0) k++;
        if (k >= N) {
          for (int u = i + 1; u < N; u++) g[u] = c(u, j) - psi;
          break;
        }
        j = k;
        b = Y[j];
        psi = c(i, j) - g[i];
      }
    }
    v = cost;
    double mean = 0;
    for (int u = 0; u < N; u++) mean += g[u] * P[u];
    for (int u = 0; u < N; u++) g[u] -= mean;
  } else if (L == "sob") {
    static double qc = 1e300;
    static vector<double> M;
    static int Nc = 0;
    if (qc != q || Nc != N) {
      M.assign((size_t)N * N, 0);
      for (int k = 1; k < N; k++) {
        double s0 = 2 * std::sin(M_PI * k / (2.0 * N)), mu = std::pow(1 / (s0 * s0), q);
        vector<double> c(N);
        for (int i = 0; i < N; i++) c[i] = std::sqrt(2.0 / N) * std::cos(M_PI * k * (i + .5) / N);
        for (int i = 0; i < N; i++)
          for (int j = 0; j < N; j++) M[(size_t)i * N + j] += mu * c[i] * c[j];
      }
      qc = q;
      Nc = N;
    }
    vector<double> e(N);
    for (int i = 0; i < N; i++) e[i] = (double)p[i] - y[i];
    for (int i = 0; i < N; i++) {
      double a = 0;
      const double* m = &M[(size_t)i * N];
      for (int j = 0; j < N; j++) a += m[j] * e[j];
      v += e[i] * a;
      g[i] = 2 * a;
    }
  } else if (L == "mse") {
    for (int i = 0; i < N; i++) {
      double e = (double)p[i] - y[i];
      v += e * e;
      g[i] = 2 * e;
    }
  } else if (L == "tv") {
    for (int i = 0; i < N; i++) {
      double e = (double)p[i] - y[i];
      v += std::fabs(e);
      g[i] = e > 0 ? 1 : (e < 0 ? -1 : 0);
    }
  } else if (L == "lp") {
    for (int i = 0; i < N; i++) {
      double e = (double)p[i] - y[i], a = std::fabs(e);
      v += std::pow(a, q);
      g[i] = (a > 0 ? q * std::pow(a, q - 1) : 0) * (e > 0 ? 1 : -1);
    }
  } else if (L == "l2u") {
    for (int i = 0; i < N; i++) {
      double e = (double)p[i] - y[i];
      v += e * e;
      g[i] = e;
    }
    v = std::sqrt(v + 1e-16);
    for (int i = 0; i < N; i++) g[i] /= v;
  } else if (L == "kl") {
    const double e = 1e-8;
    for (int i = 0; i < N; i++) {
      double yy = y[i], pp = p[i] + e;
      if (yy > 0) {
        v += yy * std::log(yy / pp);
        g[i] = -yy / pp;
      } else
        g[i] = 0;
    }
  } else if (L == "alpha") {
    const double e = 1e-8;
    double s = 0;
    for (int i = 0; i < N; i++) {
      double yy = y[i], pp = p[i] + e;
      if (yy > 0) {
        double r = std::pow(yy / pp, q);
        s += r * pp;
        g[i] = -r / q;
      } else
        g[i] = 0;
    }
    v = (1 - s) / (q * (1 - q));
  } else if (L == "jsd") {
    const double e = 1e-8;
    for (int i = 0; i < N; i++) {
      double yy = std::min(std::max((double)y[i], e), 1.0), pp = std::min(std::max((double)p[i], e), 1.0),
             m = .5 * (yy + pp);
      v += .5 * (yy * std::log(yy / (m + e) + e) + pp * std::log(pp / (m + e) + e));
      g[i] = (p[i] < e) ? 0 : .5 * std::log(pp / m);
    }
  } else if (L == "hell2") {
    const double e = 1e-12;
    for (int i = 0; i < N; i++) {
      double a = std::sqrt((double)y[i]), b = std::sqrt((double)p[i] + e);
      v += .5 * (a - b) * (a - b);
      g[i] = .5 * (1 - a / b);
    }
  } else if (L == "hell") {
    const double e = 1e-12;
    for (int i = 0; i < N; i++) {
      double a = std::sqrt((double)y[i]), b = std::sqrt((double)p[i] + e);
      v += .5 * (a - b) * (a - b);
      g[i] = .5 * (1 - a / b);
    }
    v = std::sqrt(v + 1e-16);
    for (int i = 0; i < N; i++) g[i] /= 2 * v;
  } else if (L == "cosine" || L == "sam") {
    double d = 0, a = 1e-8, b = 1e-8;
    for (int i = 0; i < N; i++) {
      d += (double)y[i] * p[i];
      a += (double)y[i] * y[i];
      b += (double)p[i] * p[i];
    }
    a = std::sqrt(a);
    b = std::sqrt(b);
    double c = d / (a * b + 1e-8);
    for (int i = 0; i < N; i++) g[i] = -(y[i] / (a * b) - c * p[i] / (b * b));
    v = 1 - c;
    if (L == "sam") {
      double cc = std::min(std::max(c, -1.0), 1.0 - 1e-7);
      v = std::acos(cc);
      double k = 1 / std::sqrt(1 - cc * cc);
      for (int i = 0; i < N; i++) g[i] *= k;
    }
  } else {
    fprintf(stderr, "unknown loss %s\n", L.c_str());
    exit(1);
  }
  return v;
}
static double lossgrad(const Loss& L, int B, const float* Y, const float* P, float* G) {
  int N = L.N;
  double tot = 0;
  vector<double> g(N), h(N);
  for (int n = 0; n < B; n++) {
    double v = one(L.name, L.q, N, Y + (size_t)n * N, P + (size_t)n * N, g.data());
    if (L.mix != 0) {
      double v2 = one(L.name2, L.q2, N, Y + (size_t)n * N, P + (size_t)n * N, h.data());
      v = (1 - L.mix) * v + L.mix * v2;
      for (int i = 0; i < N; i++) g[i] = (1 - L.mix) * g[i] + L.mix * h[i];
    }
    tot += v * L.scale;
    if (G)
      for (int i = 0; i < N; i++) G[(size_t)n * N + i] = (float)(g[i] * L.scale / B);
  }
  return tot / B;
}
struct Work {
  float* Xb;
  MKL_BF16* bX;
  vector<float*> H, D;
  vector<MKL_BF16*> bH, bD;
  float *Z, *P, *G;
  vector<vector<float>> mask;
};
static void mm(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, int m, int n, int k, const float* a, const MKL_BF16* ab, int lda,
               const float* b, const MKL_BF16* bb, int ldb, float* c, int ldc) {
  if (USE_BF)
    cblas_gemm_bf16bf16f32(CblasRowMajor, ta, tb, m, n, k, 1.f, ab, lda, bb, ldb, 0.f, c, ldc);
  else
    cblas_sgemm(CblasRowMajor, ta, tb, m, n, k, 1.f, a, lda, b, ldb, 0.f, c, ldc);
}
static void forward(Net& net, Work& w, const Csr& X, const int* sel, int B, const vector<float>& drop, VR* rng) {
  int Lh = net.d.size() - 2;
  int din = net.d[0];
  memset(w.Xb, 0, 4L * B * din);
  if (!X.val.empty()) {
    for (int n = 0; n < B; n++) memcpy(w.Xb + (size_t)n * din, X.val.data() + (size_t)sel[n] * din, 4L * din);
  } else
    for (int n = 0; n < B; n++) {
      int r = sel[n];
      for (int k = X.ptr[r]; k < X.ptr[r + 1]; k++) w.Xb[(size_t)n * din + X.idx[k]] = 1.f;
    }
  if (USE_BF) cvt(w.Xb, w.bX, (long)B * din);
  for (int l = 0; l < Lh; l++) {
    int c = net.d[l + 1];
    {
      mm(CblasNoTrans, CblasNoTrans, B, c, net.d[l], l ? w.H[l - 1] : w.Xb, l ? w.bH[l - 1] : w.bX, net.d[l],
         net.W[l].w, net.W[l].bw, c, w.H[l], c);
      for (int n = 0; n < B; n++) {
        float *o = w.H[l] + (size_t)n * c, *bb = net.B[l].w;
        for (int j = 0; j < c; j++) o[j] += bb[j];
      }
    }
    size_t T = (size_t)B * c;
    float* h = w.H[l];
    if (rng && drop[l] > 0) {
      double keep = 1 - drop[l];
      __m512i th = _mm512_set1_epi32((int)(uint32_t)std::llround(keep * 4294967295.0));
      __m512 inv = _mm512_set1_ps((float)(1 / keep)), z0 = _mm512_setzero_ps();
      float* mk = w.mask[l].data();
      size_t i = 0;
      for (; i + 16 <= T; i += 16) {
        __mmask16 k = _mm512_cmplt_epu32_mask(rng->next(), th);
        __m512 x = _mm512_loadu_ps(h + i);
        k = _mm512_mask_cmp_ps_mask(k, x, z0, _CMP_GT_OQ);
        __m512 o = _mm512_maskz_mov_ps(k, inv);
        _mm512_storeu_ps(mk + i, o);
        _mm512_storeu_ps(h + i, _mm512_mul_ps(x, o));
      }
      for (; i < T; i++) {
        uint32_t r = (uint32_t)_mm512_cvtsi512_si32(rng->next());
        float a = (r < keep * 4294967295.0) ? (float)(1 / keep) : 0.f;
        float on = h[i] > 0 ? a : 0.f;
        mk[i] = on;
        h[i] *= on;
      }
    } else {
      float* mk = w.mask[l].data();
      for (size_t i = 0; i < T; i++) {
        float on = h[i] > 0 ? 1.f : 0.f;
        mk[i] = on;
        h[i] *= on;
      }
    }
    if (USE_BF) cvt(h, w.bH[l], T);
  }
  int N = net.d.back(), k = net.d[Lh];
  mm(CblasNoTrans, CblasNoTrans, B, N, k, w.H[Lh - 1], w.bH[Lh - 1], k, net.W[Lh].w, net.W[Lh].bw, N, w.Z, N);
  for (int n = 0; n < B; n++) {
    float *z = w.Z + (size_t)n * N, *p = w.P + (size_t)n * N;
    double s = 2e-6;
    for (int i = 0; i < N; i++) {
      z[i] += net.B[Lh].w[i];
      float o = z[i] > 20 ? z[i] : (z[i] < -15 ? std::exp(z[i]) : std::log1p(std::exp(z[i])));
      p[i] = o;
      s += o;
    }
    for (int i = 0; i < N; i++) p[i] /= (float)s;
  }
}
static void refreshbf(Net& net) {
  if (USE_BF)
    for (size_t l = 0; l < net.W.size(); l++) cvt(net.W[l].w, net.W[l].bw, net.W[l].n);
}
static void backward(Net& net, Work& w, const Csr& X, const int* sel, int B) {
  int Lh = net.d.size() - 2, N = net.d.back();
  float* dZ = w.D[Lh];
  for (int n = 0; n < B; n++) {
    float *z = w.Z + (size_t)n * N, *p = w.P + (size_t)n * N, *g = w.G + (size_t)n * N, *d = dZ + (size_t)n * N;
    double s = 2e-6, gp = 0;
    for (int i = 0; i < N; i++) {
      float o = z[i] > 20 ? z[i] : (z[i] < -15 ? std::exp(z[i]) : std::log1p(std::exp(z[i])));
      s += o;
      gp += (double)g[i] * p[i];
    }
    for (int i = 0; i < N; i++) {
      float sg = z[i] >= 0 ? 1 / (1 + std::exp(-z[i])) : std::exp(z[i]) / (1 + std::exp(z[i]));
      d[i] = (float)((g[i] - gp) / s) * sg;
    }
  }
  for (int l = Lh; l >= 1; l--) {
    int c = net.d[l + 1], k = net.d[l];
    if (USE_BF) cvt(w.D[l], w.bD[l], (size_t)B * c);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, k, c, B, 1.f, w.H[l - 1], k, w.D[l], c, 0.f, net.W[l].g, c);
    memset(net.B[l].g, 0, 4L * c);
    for (int n = 0; n < B; n++) cblas_saxpy(c, 1.f, w.D[l] + (size_t)n * c, 1, net.B[l].g, 1);
    mm(CblasNoTrans, CblasTrans, B, k, c, w.D[l], w.bD[l], c, net.W[l].w, net.W[l].bw, c, w.D[l - 1], k);
    size_t T = (size_t)B * k;
    float *mk = w.mask[l - 1].data(), *d = w.D[l - 1];
    for (size_t i = 0; i < T; i++) d[i] *= mk[i];
  }
  int h1 = net.d[1];
  memset(net.B[0].g, 0, 4L * h1);
  for (int n = 0; n < B; n++) cblas_saxpy(h1, 1.f, w.D[0] + (size_t)n * h1, 1, net.B[0].g, 1);
}
static void update0(Net& net, Work& w, const Csr& X, const int* sel, int B, float lr, int t) {
  Mat& W0 = net.W[0];
  int din = net.d[0], h1 = net.d[1];
  double at = lr * std::sqrt(1 - std::pow(0.999, t)) / (1 - std::pow(0.9, t));
  if (!X.val.empty()) {
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, din, h1, B, 1.f, w.Xb, din, w.D[0], h1, 0.f, W0.g, h1);
    adam(W0, lr, t);
    return;
  }
  static vector<int> cnt, rowptr, samp;
  cnt.assign(din + 1, 0);
  int nn = 0;
  for (int n = 0; n < B; n++) {
    int r = sel[n];
    for (int k = X.ptr[r]; k < X.ptr[r + 1]; k++) {
      cnt[X.idx[k] + 1]++;
      nn++;
    }
  }
  rowptr = cnt;
  for (int i = 0; i < din; i++) rowptr[i + 1] += rowptr[i];
  samp.resize(nn);
  vector<int> pos(rowptr.begin(), rowptr.end() - 1);
  for (int n = 0; n < B; n++) {
    int r = sel[n];
    for (int k = X.ptr[r]; k < X.ptr[r + 1]; k++) samp[pos[X.idx[k]]++] = n;
  }
  static float* buf = al(4096);
  for (int i = 0; i < din; i++) {
    int a = rowptr[i], b = rowptr[i + 1];
    if (a == b) {
      adamrow(W0, (size_t)i * h1, h1, nullptr, at);
      continue;
    }
    memset(buf, 0, 4L * h1);
    int k = a;
    for (; k + 4 <= b; k += 4) {
      const float *p0 = w.D[0] + (size_t)samp[k] * h1, *p1 = w.D[0] + (size_t)samp[k + 1] * h1,
                  *p2 = w.D[0] + (size_t)samp[k + 2] * h1, *p3 = w.D[0] + (size_t)samp[k + 3] * h1;
      for (int j = 0; j < h1; j++) buf[j] += p0[j] + p1[j] + p2[j] + p3[j];
    }
    for (; k < b; k++) {
      const float* p0 = w.D[0] + (size_t)samp[k] * h1;
      for (int j = 0; j < h1; j++) buf[j] += p0[j];
    }
    adamrow(W0, (size_t)i * h1, h1, buf, at);
  }
}
static void predict(Net& net, Work& w, const Set& S, vector<float>& out, int bs) {
  int N = net.d.back(), n = S.X.n;
  out.resize((size_t)n * N);
  vector<int> sel(bs);
  vector<float> nd(net.d.size(), 0.f);
  for (int a = 0; a < n; a += bs) {
    int B = std::min(bs, n - a);
    for (int i = 0; i < B; i++) sel[i] = a + i;
    forward(net, w, S.X, sel.data(), B, nd, nullptr);
    memcpy(out.data() + (size_t)a * N, w.P, 4L * B * N);
  }
}
int main(int argc, char** argv) {
  std::map<string, string> a;
  for (int i = 1; i < argc; i++) {
    string s = argv[i];
    size_t e = s.find('=');
    a[s.substr(0, e)] = s.substr(e + 1);
  }
  auto S = [&](const char* k, const char* d) { return a.count(k) ? a[k] : string(d); };
  auto F = [&](const char* k, double d) { return a.count(k) ? atof(a[k].c_str()) : d; };
  mkl_set_num_threads((int)F("threads", 1));
  USE_BF = F("bf16", 0) > 0;
  if (USE_BF) mkl_enable_instructions(MKL_ENABLE_AVX512_E4);
  FILE* f = fopen(S("data", "").c_str(), "rb");
  if (!f) {
    fprintf(stderr, "no data\n");
    return 1;
  }
  int din, dout;
  rd(f, &din, 4);
  rd(f, &dout, 4);
  Set tr = load(f, dout, din), va = load(f, dout, din), te = load(f, dout, din);
  fclose(f);
  int seed = (int)F("seed", 0), epochs = (int)F("epochs", 250), pat = (int)F("patience", 20), bs = (int)F("batch", 256);
  double lr = F("lr", 2e-5), l2s = F("l2scale", 1), frac = F("frac", 1), dropf = F("dropscale", 1);
  Loss L;
  L.name = S("loss", "jsd");
  L.q = F("q", 2);
  L.scale = F("scale", 1);
  L.mix = F("mix", 0);
  L.name2 = S("loss2", "jsd");
  L.q2 = F("q2", 2);
  L.N = dout;
  string out = S("out", "run");
  vector<int> snap;
  {
    string s = S("snap", "");
    size_t p = 0;
    while (p < s.size()) {
      size_t c = s.find(',', p);
      if (c == string::npos) c = s.size();
      snap.push_back(atoi(s.substr(p, c - p).c_str()));
      p = c + 1;
    }
  }
  Net net;
  net.d = {din};
  {
    string hs = S("hid", "1500,1000,600,350");
    size_t p = 0;
    while (p < hs.size()) {
      size_t c = hs.find(',', p);
      if (c == string::npos) c = hs.size();
      net.d.push_back(atoi(hs.substr(p, c - p).c_str()));
      p = c + 1;
    }
  }
  net.d.push_back(dout);
  const int LL = (int)net.d.size() - 1;
  vector<float> l2(LL, (float)F("l2", 0));
  l2[LL - 1] = 0;
  vector<float> drop(LL - 1, (float)F("drop", 0.1));
  if (LL == 5 && F("paper", a.count("hid") ? 0 : 1) > 0) {
    l2 = {1e-5f, 1e-5f, 1e-5f, 1e-4f, 0};
    drop = {0.15f, 0.15f, 0.10f, 0.10f};
  }
  for (auto& x : drop) x *= dropf;
  Rng ig(1000003ULL * (42 + seed) + 17);
  for (int l = 0; l < LL; l++) {
    net.W.push_back(mk(net.d[l], net.d[l + 1], (float)(l2[l] * l2s)));
    net.B.push_back(mk(1, net.d[l + 1], 0));
    double lim = std::sqrt(6.0 / (net.d[l] + net.d[l + 1]));
    std::uniform_real_distribution<double> u(-lim, lim);
    for (size_t i = 0; i < net.W[l].n; i++) net.W[l].w[i] = (float)u(ig);
  }
  Work w;
  for (int l = 1; l <= LL; l++) {
    size_t T = (size_t)bs * net.d[l];
    if (l < LL) {
      w.H.push_back(al(T));
      w.bH.push_back(alb(T));
      w.mask.emplace_back(T);
    }
    w.D.push_back(al(T));
    w.bD.push_back(alb(T));
  }
  w.Xb = al((size_t)bs * din);
  w.bX = alb((size_t)bs * din);
  w.Z = al((size_t)bs * dout);
  w.P = al((size_t)bs * dout);
  w.G = al((size_t)bs * dout);
  VR rng(777ULL + 42 + seed);
  Rng sh(99991ULL * (42 + seed) + 5);
  int ntr = (int)std::lround(tr.X.n * frac);
  vector<int> perm(tr.X.n);
  for (int i = 0; i < tr.X.n; i++) perm[i] = i;
  if (frac < 1) {
    Rng fr(31337ULL + (int)F("fracseed", 0));
    std::shuffle(perm.begin(), perm.end(), fr);
    perm.resize(ntr);
  }
  vector<float> pv, pt, best_v, best_t, Yb((size_t)bs * dout);
  double best = 1e300;
  int be = -1, wait = 0, step = 0;
  vector<vector<float>> bw(2 * LL);
  FILE* h = fopen((out + ".hist").c_str(), "w");
  auto t0 = std::chrono::steady_clock::now();
  refreshbf(net);
  int e;
  int sw = (int)F("switch", 0);
  Loss LA = L, LB = L;
  if (sw > 0) {
    LB.name = L.name2;
    LB.q = L.q2;
    LB.mix = 0;
    LA.mix = 0;
    LB.scale = F("scale2", 1);
  }
  for (e = 1; e <= epochs; e++) {
    if (sw > 0) {
      L = e <= sw ? LB : LA;
      if (e == sw + 1) {
        best = 1e300;
        wait = 0;
      }
    }
    std::shuffle(perm.begin(), perm.end(), sh);
    double tl = 0;
    for (int s = 0; s < ntr; s += bs) {
      int B = std::min(bs, ntr - s);
      for (int i = 0; i < B; i++)
        memcpy(Yb.data() + (size_t)i * dout, tr.Y.data() + (size_t)perm[s + i] * dout, 4L * dout);
      forward(net, w, tr.X, perm.data() + s, B, drop, &rng);
      tl += lossgrad(L, B, Yb.data(), w.P, w.G) * B;
      backward(net, w, tr.X, perm.data() + s, B);
      step++;
      update0(net, w, tr.X, perm.data() + s, B, (float)lr, step);
      adam(net.B[0], (float)lr, step);
      for (int l = 1; l < LL; l++) {
        adam(net.W[l], (float)lr, step);
        adam(net.B[l], (float)lr, step);
      }
      refreshbf(net);
    }
    predict(net, w, va, pv, bs);
    double vl = 0;
    for (int n = 0; n < va.X.n; n += 1024) {
      int B = std::min(1024, va.X.n - n);
      vl += lossgrad(L, B, va.Y.data() + (size_t)n * dout, pv.data() + (size_t)n * dout, nullptr) * B;
    }
    vl /= va.X.n;
    double pen = 0;
    for (int l = 0; l < LL; l++)
      if (net.W[l].l2 > 0) {
        double z = cblas_snrm2(net.W[l].n, net.W[l].w, 1);
        pen += net.W[l].l2 * z * z;
      }
    double mon = vl + pen;
    fprintf(h, "%d %.8g %.8g %.8g\n", e, tl / ntr, vl, pen);
    fflush(h);
    bool sn = std::find(snap.begin(), snap.end(), e) != snap.end();
    if (sn) predict(net, w, te, pt, bs);
    if (sn) {
      FILE* o = fopen((out + ".snap" + std::to_string(e)).c_str(), "wb");
      fwrite(pt.data(), 4, pt.size(), o);
      fclose(o);
    }
    if (mon < best) {
      best = mon;
      be = e;
      wait = 0;
      best_v = pv;
      for (int l = 0; l < LL; l++) {
        bw[2 * l].assign(net.W[l].w, net.W[l].w + net.W[l].n);
        bw[2 * l + 1].assign(net.B[l].w, net.B[l].w + net.B[l].n);
      }
    } else if (++wait >= pat)
      break;
  }
  if (e > epochs) e = epochs;
  fclose(h);
  for (int l = 0; l < LL; l++) {
    memcpy(net.W[l].w, bw[2 * l].data(), 4 * net.W[l].n);
    memcpy(net.B[l].w, bw[2 * l + 1].data(), 4 * net.B[l].n);
  }
  refreshbf(net);
  predict(net, w, te, best_t, bs);
  if (F("predtrain", 0) > 0) {
    vector<float> pq;
    predict(net, w, tr, pq, bs);
    FILE* q = fopen((out + ".trpred").c_str(), "wb");
    fwrite(pq.data(), 4, pq.size(), q);
    fclose(q);
  }
  FILE* o = fopen((out + ".pred").c_str(), "wb");
  fwrite(best_v.data(), 4, best_v.size(), o);
  fwrite(best_t.data(), 4, best_t.size(), o);
  fclose(o);
  if (F("savew", 0) > 0) {
    o = fopen((out + ".w").c_str(), "wb");
    for (auto& x : bw) fwrite(x.data(), 4, x.size(), o);
    fclose(o);
  }
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  o = fopen((out + ".meta").c_str(), "w");
  fprintf(o, "best_epoch %d\nlast_epoch %d\nbest_monitor %.8g\nseconds %.1f\n", be, e, best, sec);
  fclose(o);
  printf("%s best_epoch=%d last=%d monitor=%.6g time=%.1fs\n", out.c_str(), be, e, best, sec);
}
