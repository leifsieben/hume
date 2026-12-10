// Autocorrelation descriptors on the hydrogen-added graph, following Mordred definitions.
#ifndef HUME_AUTOCORR_H
#define HUME_AUTOCORR_H

#include <cmath>
#include <cstdio>
#include <vector>

// The ten weight vectors and the element tables they read, generated from mordred itself by
// cpp/gen_ac_tables.py. Included from cpp/ rather than copied so there is exactly one of each in
// the repository -- the same arrangement crippen_typer.h has with cpp/crippen_tables.h.
#include "ac_weights.h"

namespace autocorr {

inline constexpr int NL = 9;    // lags 0..8
inline constexpr int NVAR = 6;  // ATS, AATS, ATSC, AATSC, MATS, GATS -- this order is fixed
inline constexpr int BIG = 1 << 20;
inline constexpr int N_COLS = NVAR * NL * NW;   // 648 = 6 x 9 x 12

// out is laid out [variant][lag][weight]. This is the order cpp/values_ac.txt is written in and
// the order verify_ac.py reads, so it is part of the format rather than an implementation
// detail: col_name() below is the only place that has to know it.
inline const char *col_name(int i) {
  static const char *VAR[NVAR] = {"ATS", "AATS", "ATSC", "AATSC", "MATS", "GATS"};
  static const char *WT[NW] = {"c", "d", "dv", "i", "p", "v", "se", "pe", "are", "Z",
                               "m", "s"};
  static char buf[16][24];
  static int slot = 0;
  const int q = i % NW, k = (i / NW) % NL, v = i / (NL * NW);
  char *b = buf[slot = (slot + 1) % 16];
  std::snprintf(b, 24, "%s%d%s", VAR[v], k, WT[q]);
  return b;
}

//! The hydrogen-added molecule, in the shape ac_weights.h wants. `at` is AtomRec, defined there.
struct Mol {
  int n = 0, nb = 0;
  std::vector<AtomRec> at;
  std::vector<double> w;                       // n * NW, atom-major
  std::vector<int> bu, bv;
  std::vector<std::vector<int>> adj;
};

//! Reused across molecules so the timed loop does not allocate.
struct Work {
  std::vector<int> D;
  std::vector<double> mean, csq, ats, atsc, gea, cnt;
};

inline void distances(const Mol &m, std::vector<int> &D) {
  D.assign((size_t)m.n * m.n, BIG);
  std::vector<int> q(m.n);
  for (int s = 0; s < m.n; s++) {
    int *d = &D[(size_t)s * m.n];
    d[s] = 0;
    int head = 0, tail = 0;
    q[tail++] = s;
    while (head < tail) {
      int u = q[head++];
      for (int v : m.adj[u])
        if (d[v] == BIG) { d[v] = d[u] + 1; q[tail++] = v; }
    }
  }
}

//! All N_COLS values for one molecule. NaN where Mordred returns NaN.
inline void row(Mol &m, Work &W, double *out) {
  const int n = m.n;
  distances(m, W.D);
  ac_weights(m.at, m.adj, m.w);
  std::vector<int> &D = W.D;

  // Per-weight availability, mordred's AtomicProperty.calculate() fail path. One non-finite
  // atom kills that weight's 54 columns and nothing else.
  bool okw[NW];
  for (int j = 0; j < NW; j++) okw[j] = true;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < NW; j++)
      if (!std::isfinite(m.w[(size_t)i * NW + j])) okw[j] = false;
  // Substitute zero so a dead weight cannot make the arithmetic below NaN-bound; the columns
  // are independent per weight, and every cell of a dead one is overwritten with NaN at the end.
  for (int j = 0; j < NW; j++)
    if (!okw[j])
      for (int i = 0; i < n; i++) m.w[(size_t)i * NW + j] = 0.0;

  W.mean.assign(NW, 0.0);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < NW; j++) W.mean[j] += m.w[(size_t)i * NW + j];
  for (int j = 0; j < NW; j++) W.mean[j] /= n;
  std::vector<double> &mean = W.mean;

  // sum of centred squares, per weight -- the denominator both MATS and GATS are built on
  W.csq.assign(NW, 0.0);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < NW; j++) {
      double c = m.w[(size_t)i * NW + j] - mean[j];
      W.csq[j] += c * c;
    }
  std::vector<double> &csq = W.csq;

  W.ats.assign((size_t)NL * NW, 0.0);
  W.atsc.assign((size_t)NL * NW, 0.0);
  W.gea.assign((size_t)NL * NW, 0.0);
  W.cnt.assign(NL, 0.0);
  std::vector<double> &ats = W.ats, &atsc = W.atsc, &gea = W.gea, &cnt = W.cnt;

  // lag 0: the self-pairs. Not halved, and Delta_0 = A.
  cnt[0] = n;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < NW; j++) {
      double v = m.w[(size_t)i * NW + j], c = v - mean[j];
      ats[(size_t)0 * NW + j] += v * v;
      atsc[(size_t)0 * NW + j] += c * c;
    }

  for (int i = 0; i < n; i++)
    for (int j = i + 1; j < n; j++) {
      int d = D[(size_t)i * n + j];
      if (d <= 0 || d >= NL) continue;
      cnt[d] += 1.0;
      const double *wi = &m.w[(size_t)i * NW], *wj = &m.w[(size_t)j * NW];
      double *a = &ats[(size_t)d * NW], *ac = &atsc[(size_t)d * NW], *g = &gea[(size_t)d * NW];
      for (int q = 0; q < NW; q++) {
        double vi = wi[q], vj = wj[q];
        a[q] += vi * vj;
        ac[q] += (vi - mean[q]) * (vj - mean[q]);
        double df = vi - vj;
        g[q] += df * df;
      }
    }

  const double NaN = std::nan("");
  for (int k = 0; k < NL; k++)
    for (int q = 0; q < NW; q++) {
      double gsum = cnt[k];                       // already the UNORDERED pair count
      double A = ats[(size_t)k * NW + q], C = atsc[(size_t)k * NW + q];
      double den_m = csq[q] / n;
      double den_g = (n > 1) ? csq[q] / (n - 1) : 0.0;
      double aatsc = gsum > 0 ? C / gsum : NaN;
      int base = (k * NW + q);
      if (!okw[q]) {
        for (int v = 0; v < NVAR; v++) out[v * NL * NW + base] = NaN;
        continue;
      }
      out[0 * NL * NW + base] = A;
      out[1 * NL * NW + base] = gsum > 0 ? A / gsum : NaN;
      out[2 * NL * NW + base] = C;
      out[3 * NL * NW + base] = aatsc;
      out[4 * NL * NW + base] = (den_m != 0.0) ? aatsc / den_m : NaN;
      // GATS numerator: sum over ORDERED pairs / (4 gsum) == sum over unordered / (2 gsum)
      out[5 * NL * NW + base] =
          (n > 1 && gsum > 0 && den_g != 0.0)
              ? (gea[(size_t)k * NW + q] / (2.0 * gsum)) / den_g
              : NaN;
    }
}

}  // namespace autocorr

#endif
