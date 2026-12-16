// Mordred-compatible ring counts and fused-ring predicates.
#ifndef HUME_RINGCOUNT_H
#define HUME_RINGCOUNT_H

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ringcount {

static constexpr int N_COLS = 52;   // 49 + the three the emit filter found missing

// arom / hetero are tri-state, matching mordred's `None / True / False`.
enum { ANY = -1, NO = 0, YES = 1 };

struct Spec {
  const char *name;   // mordred's own __str__ for this parameter tuple
  int order;          // -1 == None
  int greater;        // bool
  int fused;          // bool
  int arom;           // ANY / YES / NO
  int hetero;         // ANY / YES / NO
};

// The dedupe survivors, IN mordred's preset() ORDER.
//
// THREE WERE MISSING AND THE EMIT FILTER FOUND THEM. Applying the deduplication to the emitted
// set turned up `nAHRing`, `n8FARing` and `nG12FaHRing` as columns the dedup had SELECTED and
// this table did not supply -- the build computed only their case partners `naHRing`, `n8FaRing`
// and `nG12FAHRing`, which are different quantities (lowercase `a` is AROMATIC, uppercase `A` is
// ALIPHATIC). They are inserted in preset order: `nAHRing` heads the unfused/aliphatic/hetero
// group the way `naHRing` heads the aromatic one, `n8FARing` sorts by size before `n9FARing`,
// and `nG12FaHRing` closes the fused/aromatic/hetero group the way every other G12 entry closes
// its own. selfCheck() re-derives all three tuples from the name and refuses to load on a
// mismatch, so a wrong guess here is a load error and not a wrong column. Generated from mordred's own
// RingCount.preset() and filtered against data/dedupe.json; selfCheck() re-derives every
// parameter tuple from the name string and refuses to load if the two disagree.
static const Spec COLS[N_COLS] = {
    {"n3Ring", 3, 0, 0, ANY, ANY},        {"n4Ring", 4, 0, 0, ANY, ANY},
    {"n5Ring", 5, 0, 0, ANY, ANY},        {"n6Ring", 6, 0, 0, ANY, ANY},
    {"n7Ring", 7, 0, 0, ANY, ANY},        {"nG12Ring", 12, 1, 0, ANY, ANY},
    {"n3HRing", 3, 0, 0, ANY, YES},       {"n4HRing", 4, 0, 0, ANY, YES},
    {"n5HRing", 5, 0, 0, ANY, YES},       {"n6HRing", 6, 0, 0, ANY, YES},
    {"n7HRing", 7, 0, 0, ANY, YES},       {"naRing", -1, 0, 0, YES, ANY},
    {"n5aRing", 5, 0, 0, YES, ANY},       {"n6aRing", 6, 0, 0, YES, ANY},
    {"naHRing", -1, 0, 0, YES, YES},      {"n6aHRing", 6, 0, 0, YES, YES},
    {"nARing", -1, 0, 0, NO, ANY},        {"n5ARing", 5, 0, 0, NO, ANY},
    {"n6ARing", 6, 0, 0, NO, ANY},        {"nAHRing", -1, 0, 0, NO, YES},
    {"n5AHRing", 5, 0, 0, NO, YES},
    {"n6AHRing", 6, 0, 0, NO, YES},       {"nFRing", -1, 0, 1, ANY, ANY},
    {"n7FRing", 7, 0, 1, ANY, ANY},       {"n8FRing", 8, 0, 1, ANY, ANY},
    {"n9FRing", 9, 0, 1, ANY, ANY},       {"n10FRing", 10, 0, 1, ANY, ANY},
    {"n11FRing", 11, 0, 1, ANY, ANY},     {"n12FRing", 12, 0, 1, ANY, ANY},
    {"nG12FRing", 12, 1, 1, ANY, ANY},    {"nFHRing", -1, 0, 1, ANY, YES},
    {"n9FHRing", 9, 0, 1, ANY, YES},      {"n10FHRing", 10, 0, 1, ANY, YES},
    {"nG12FHRing", 12, 1, 1, ANY, YES},   {"nFaRing", -1, 0, 1, YES, ANY},
    {"n8FaRing", 8, 0, 1, YES, ANY},      {"n9FaRing", 9, 0, 1, YES, ANY},
    {"n10FaRing", 10, 0, 1, YES, ANY},    {"nG12FaRing", 12, 1, 1, YES, ANY},
    {"nFaHRing", -1, 0, 1, YES, YES},     {"n10FaHRing", 10, 0, 1, YES, YES},
    {"nG12FaHRing", 12, 1, 1, YES, YES},
    {"nFARing", -1, 0, 1, NO, ANY},       {"n8FARing", 8, 0, 1, NO, ANY},
    {"n9FARing", 9, 0, 1, NO, ANY},
    {"n10FARing", 10, 0, 1, NO, ANY},     {"nG12FARing", 12, 1, 1, NO, ANY},
    {"nFAHRing", -1, 0, 1, NO, YES},      {"n8FAHRing", 8, 0, 1, NO, YES},
    {"n9FAHRing", 9, 0, 1, NO, YES},      {"n10FAHRing", 10, 0, 1, NO, YES},
    {"nG12FAHRing", 12, 1, 1, NO, YES},
};

struct Mol {
  int n = 0;
  std::vector<int32_t> z;         // GetAtomicNum()
  std::vector<uint8_t> arom;      // GetIsAromatic()
  std::vector<int32_t> ring_off;  // n_rings + 1 entries
  std::vector<int32_t> ring_at;   // concatenated ring atom indices

  int n_rings() const { return ring_off.empty() ? 0 : (int)ring_off.size() - 1; }

  void alloc(int natoms) {
    n = natoms;
    z.assign(n, 0);
    arom.assign(n, 0);
    ring_off.assign(1, 0);
    ring_at.clear();
  }
  void add_ring(const int32_t *atoms, int k) {
    for (int q = 0; q < k; ++q) ring_at.push_back(atoms[q]);
    ring_off.push_back((int32_t)ring_at.size());
  }
};

// Reused across molecules so the hot loop makes no allocation.
struct Scratch {
  std::vector<int32_t> stamp;   // per atom: which ring last touched it
  std::vector<int32_t> parent;  // union-find over rings
  std::vector<int32_t> comp;    // component id per ring, -1 if unfused
  std::vector<uint8_t> seen;    // per atom, for the fused-system union
  // per-object (ring or fused system) properties: size, all-aromatic, has-hetero
  std::vector<int32_t> sz;
  std::vector<uint8_t> ar, het;
  std::vector<int32_t> members;
  std::vector<uint8_t> touched;
  std::vector<int32_t> fsz;
  std::vector<uint8_t> farom, fhet;
};

static inline int uf_find(std::vector<int32_t> &p, int x) {
  while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
  return x;
}

// One ring's three properties. `size` is the number of DISTINCT atoms, because mordred measures
// len(frozenset(ring)) and not len(ring); `stamp` is the distinctness test and is left dirty on
// purpose (the next caller stamps with its own tag).
static inline void ring_props(const Mol &m, Scratch &S, const int32_t *at, int k, int tag,
                              int32_t &size, uint8_t &all_arom, uint8_t &has_het) {
  int cnt = 0;
  uint8_t a = 1, h = 0;
  for (int q = 0; q < k; ++q) {
    const int i = at[q];
    if (S.stamp[i] == tag) continue;
    S.stamp[i] = tag;
    ++cnt;
    if (!m.arom[i]) a = 0;
    if (m.z[i] != 6) h = 1;
  }
  size = cnt;
  all_arom = a;
  has_het = h;
}

static inline bool passes(const Spec &s, int32_t size, uint8_t all_arom, uint8_t has_het) {
  if (s.order >= 0) {
    if (s.greater) { if (size < s.order) return false; }
    else if (size != s.order) return false;
  }
  if (s.arom != ANY && (int)(all_arom != 0) != s.arom) return false;
  if (s.hetero != ANY && (int)(has_het != 0) != s.hetero) return false;
  return true;
}

// out must have room for N_COLS doubles. Values are integer counts; they are emitted as double
// so the block shares one row type with everything else.
inline void compute(const Mol &m, double *out, Scratch &S) {
  for (int c = 0; c < N_COLS; ++c) out[c] = 0.0;
  const int R = m.n_rings();
  if (R == 0) return;

  if ((int)S.stamp.size() < m.n) S.stamp.assign(m.n, -1);
  else std::fill(S.stamp.begin(), S.stamp.begin() + m.n, -1);
  if ((int)S.seen.size() < m.n) S.seen.assign(m.n, 0);
  else std::fill(S.seen.begin(), S.seen.begin() + m.n, 0);

  // ---- plain rings -------------------------------------------------------------------------
  S.sz.assign(R, 0); S.ar.assign(R, 0); S.het.assign(R, 0);
  for (int r = 0; r < R; ++r)
    ring_props(m, S, &m.ring_at[m.ring_off[r]], m.ring_off[r + 1] - m.ring_off[r], r, S.sz[r],
               S.ar[r], S.het[r]);
  for (int c = 0; c < N_COLS; ++c) {
    if (COLS[c].fused) continue;
    int k = 0;
    for (int r = 0; r < R; ++r) k += passes(COLS[c], S.sz[r], S.ar[r], S.het[r]);
    out[c] = (double)k;
  }

  // ---- fused systems -----------------------------------------------------------------------
  // mordred short-circuits at fewer than two rings; so do we, and the union-find below would
  // give the same answer anyway (an isolated ring joins no component and is skipped).
  if (R < 2) return;

  S.parent.resize(R);
  for (int r = 0; r < R; ++r) S.parent[r] = r;
  S.touched.assign(R, 0);
  std::vector<uint8_t> &touched = S.touched;
  for (int i = 0; i < R; ++i) {
    const int bi = m.ring_off[i], ei = m.ring_off[i + 1];
    // tag i's atoms with a value no ring index can collide with
    const int tag = R + i;
    for (int q = bi; q < ei; ++q) S.stamp[m.ring_at[q]] = tag;
    for (int j = i + 1; j < R; ++j) {
      int shared = 0;
      // count DISTINCT shared atoms: |Ri & Rj| on frozensets, so a repeated atom in Rj must not
      // be counted twice. Re-stamping to a third value makes the count set-valued.
      const int bj = m.ring_off[j], ej = m.ring_off[j + 1];
      for (int q = bj; q < ej && shared < 2; ++q) {
        const int a = m.ring_at[q];
        if (S.stamp[a] == tag) { S.stamp[a] = tag + R; ++shared; }
      }
      for (int q = bj; q < ej; ++q) {  // restore i's tag for the next j
        const int a = m.ring_at[q];
        if (S.stamp[a] == tag + R) S.stamp[a] = tag;
      }
      if (shared >= 2) {
        const int ra = uf_find(S.parent, i), rb = uf_find(S.parent, j);
        if (ra != rb) S.parent[ra] = rb;
        touched[i] = touched[j] = 1;
      }
    }
  }

  // Collect each component's atom union. Only rings that acquired at least one fusion edge take
  // part -- networkx.Graph() never learns about a ring that add_edge was not called for.
  S.comp.assign(R, -1);
  int ncomp = 0;
  for (int r = 0; r < R; ++r) {
    if (!touched[r]) continue;
    const int root = uf_find(S.parent, r);
    if (S.comp[root] < 0) S.comp[root] = ncomp++;
    S.comp[r] = S.comp[root];
  }
  if (ncomp == 0) return;

  S.fsz.assign(ncomp, 0);
  S.farom.assign(ncomp, 1);
  S.fhet.assign(ncomp, 0);
  std::vector<int32_t> &fsz = S.fsz;
  std::vector<uint8_t> &farom = S.farom, &fhet = S.fhet;
  for (int c = 0; c < ncomp; ++c) {
    // clear only the atoms this component touched, on the way out
    S.members.clear();
    for (int r = 0; r < R; ++r) {
      if (S.comp[r] != c) continue;
      for (int q = m.ring_off[r]; q < m.ring_off[r + 1]; ++q) {
        const int a = m.ring_at[q];
        if (S.seen[a]) continue;
        S.seen[a] = 1;
        S.members.push_back(a);
        ++fsz[c];
        if (!m.arom[a]) farom[c] = 0;
        if (m.z[a] != 6) fhet[c] = 1;
      }
    }
    for (int a : S.members) S.seen[a] = 0;
  }
  for (int col = 0; col < N_COLS; ++col) {
    if (!COLS[col].fused) continue;
    int k = 0;
    for (int c = 0; c < ncomp; ++c) k += passes(COLS[col], fsz[c], farom[c], fhet[c]);
    out[col] = (double)k;
  }
}

// -----------------------------------------------------------------------------------------
// DRIFT GUARD. The only thing here derived from an upstream library is the 49-row COLS table:
// which parameter tuples mordred's RingCount.preset() yields, in what order, and what
// RingCount.__str__ names them. Nothing else in this file depends on an external table or
// constant -- the arithmetic is three predicates over a graph.
//
// So the guard checks exactly that, and it checks it in the direction a transcription error
// would break: it regenerates the FULL 138-entry preset from mordred's own nested loops, names
// every entry with mordred's own __str__ rules, and requires COLS to be a SUBSEQUENCE of that
// list with matching parameters at every position. A wrong `order`, a swapped `arom`/`hetero`,
// a fused flag on the wrong row, or two rows out of preset order all fail here rather than on
// some molecule nobody tried. cpp/verify_topo3.py then closes the loop from the other side by
// asserting these 49 names and tuples against the live mordred objects.
// -----------------------------------------------------------------------------------------
inline std::string preset_name(int order, int greater, int fused, int arom, int hetero) {
  std::string a;
  if (greater) a += "G";
  if (order >= 0) a += std::to_string(order);
  if (fused) a += "F";
  if (arom == YES) a += "a"; else if (arom == NO) a += "A";
  if (hetero == YES) a += "H"; else if (hetero == NO) a += "C";
  return "n" + a + "Ring";
}

inline void selfCheck() {
  std::vector<Spec> pre;
  std::vector<std::string> names;
  static std::vector<std::string> hold;   // owns the generated name strings
  hold.clear();
  const int aroms[3] = {ANY, YES, NO};
  const int hets[2] = {ANY, YES};
  for (int fused = 0; fused <= 1; ++fused)
    for (int ai = 0; ai < 3; ++ai)
      for (int hi = 0; hi < 2; ++hi) {
        const int a = aroms[ai], h = hets[hi];
        pre.push_back({nullptr, -1, 0, fused, a, h});
        for (int nn = (fused ? 4 : 3); nn < 13; ++nn) pre.push_back({nullptr, nn, 0, fused, a, h});
        pre.push_back({nullptr, 12, 1, fused, a, h});
      }
  if (pre.size() != 138)
    throw std::runtime_error("ringcount::selfCheck: preset size " + std::to_string(pre.size()) +
                             " != mordred's 138");
  for (auto &s : pre) hold.push_back(preset_name(s.order, s.greater, s.fused, s.arom, s.hetero));

  size_t p = 0;
  for (int c = 0; c < N_COLS; ++c) {
    const std::string want(COLS[c].name);
    size_t q = p;
    while (q < pre.size() && hold[q] != want) ++q;
    if (q == pre.size())
      throw std::runtime_error("ringcount::selfCheck: column '" + want +
                               "' is not in mordred's preset at or after preset index " +
                               std::to_string(p) + " (wrong name, or COLS out of preset order)");
    const Spec &g = pre[q];
    if (g.order != COLS[c].order || g.greater != COLS[c].greater || g.fused != COLS[c].fused ||
        g.arom != COLS[c].arom || g.hetero != COLS[c].hetero)
      throw std::runtime_error(
          "ringcount::selfCheck: '" + want + "' parameters disagree with mordred's preset: table "
          "(order=" + std::to_string(COLS[c].order) + ",greater=" + std::to_string(COLS[c].greater) +
          ",fused=" + std::to_string(COLS[c].fused) + ",arom=" + std::to_string(COLS[c].arom) +
          ",hetero=" + std::to_string(COLS[c].hetero) + ") vs preset (order=" +
          std::to_string(g.order) + ",greater=" + std::to_string(g.greater) + ",fused=" +
          std::to_string(g.fused) + ",arom=" + std::to_string(g.arom) + ",hetero=" +
          std::to_string(g.hetero) + ")");
    p = q + 1;
  }
}

}  // namespace ringcount

#endif  // HUME_RINGCOUNT_H
