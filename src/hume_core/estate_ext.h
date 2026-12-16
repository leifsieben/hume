// E-state extrema, constitutional sums and self-returning walk counts.
#ifndef HUME_ESTATE_EXT_H
#define HUME_ESTATE_EXT_H

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "estate_typer.h"
#include "topomisc.h"

namespace estate_ext {

static constexpr int N_COLS = 22;

// The eight E-state atom types that carry a MAX/MIN column in this group, in column order.
static constexpr int N_EXT = 8;
static const char *const EXT_TYPES[N_EXT] = {
    "sCH3", "ssCH2", "aaCH", "sssCH", "dssC", "aasC", "ssNH", "dO",
};

static const char *const COLS[N_COLS] = {
    "SZ",
    "MAXsCH3", "MAXssCH2", "MAXaaCH", "MAXsssCH", "MAXdssC", "MAXaasC", "MAXssNH", "MAXdO",
    "MINsCH3", "MINssCH2", "MINaaCH", "MINsssCH", "MINdssC", "MINaasC", "MINssNH", "MINdO",
    "SRW04", "SRW06", "SRW08", "SRW09", "SRW10",
};

inline const char *col_name(int i) {
  if (i < 0 || i >= N_COLS)
    throw std::runtime_error("estate_ext::col_name: column index " + std::to_string(i) +
                             " out of range 0.." + std::to_string(N_COLS - 1));
  return COLS[i];
}

// Column offsets, so the reductions below never spell an index twice.
enum : int { C_SZ = 0, C_MAX0 = 1, C_MIN0 = 9, C_SRW0 = 17 };

// The five walk orders of this group, in column order. `tr[]` is 1-based on the walk length.
static constexpr int SRW_ORDER[5] = {4, 6, 8, 9, 10};

//! Reused across molecules so the timed loop does not allocate. `wm`/`ws` are the topomisc
//! structures walkTraces() reads and writes; `prop` is the Constitutional property array.
struct Scratch {
  topomisc::Mol wm;
  topomisc::Scratch ws;
  std::vector<double> prop;
};

// Row index in estate_tbl::ROWS for each of EXT_TYPES, resolved ONCE by name.
//
// Resolving by name rather than hard-coding eight integers is deliberate: estate_tables.h is
// generated from RDKit's own `_rawD` and its row ORDER is upstream's, so a literal index would
// silently point at a different pattern if a row were ever inserted. A name that is not in the
// table is a hard error at first call, naming the column, rather than a column of NaN.
struct TypeSlots {
  int row[N_EXT];                      // estate_tbl row index of each of the eight
  int8_t slot[estate_tbl::N_ROWS];     // inverse: row index -> 0..7, or -1

  TypeSlots() {
    for (int r = 0; r < estate_tbl::N_ROWS; ++r) slot[r] = -1;
    for (int t = 0; t < N_EXT; ++t) {
      row[t] = -1;
      for (int r = 0; r < estate_tbl::N_ROWS; ++r)
        if (std::string(estate_tbl::ROWS[r].name) == EXT_TYPES[t]) { row[t] = r; break; }
      if (row[t] < 0)
        throw std::runtime_error(
            std::string("estate_ext: E-state type '") + EXT_TYPES[t] +
            "' (columns MAX" + EXT_TYPES[t] + " / MIN" + EXT_TYPES[t] +
            ") is not present in cpp/estate_tables.h -- RDKit's AtomTypes.py _rawD changed "
            "upstream and the table needs regenerating with cpp/verify_estate.py tables");
      slot[row[t]] = (int8_t)t;
    }
  }
};

// Function-local static: C++11 guarantees this is built exactly once, thread-safely.
inline const TypeSlots &typeSlots() {
  static const TypeSlots T;
  return T;
}

//! All 22 columns for one molecule. `em` is the HYDROGEN-SUPPRESSED molecule already built for
//! esttyper::aggregate(); `estate` is the per-atom E-state index (hume_blocks.h estate_from(),
//! i.e. BlockWork::ES), which the sixteen MAX/MIN columns reduce over. NaN where mordred is NaN.
//!
//! `tr_in`, if given, is `trace(A^k)` for k = 0..10 -- exactly topomisc's `tr[]`. Passing it
//! SKIPS the walkTraces call entirely, which is 70% of this group's cost (4.36 us of 6.25 us
//! per molecule, measured; see NOTES_estate.md) and is work topomisc.h already does for TSRW10.
//! It is optional rather than required because topomisc::compute() keeps `tr[]` local today,
//! and this header may not edit it.
inline void compute(const esttyper::Mol &em, const double *estate, double *out, Scratch &S,
                    const int64_t *tr_in = nullptr) {
  const double NANV = std::numeric_limits<double>::quiet_NaN();
  const int n = em.n;

  if (estate == nullptr && n > 0)
    throw std::runtime_error(
        "estate_ext::compute: the per-atom E-state index is null, but all sixteen MAX*/MIN* "
        "columns are reductions over it. Pass BlockWork::ES (hume_blocks.h estate_from()); "
        "there is no meaningful value to substitute.");

  // ---- SZ ------------------------------------------------------------------------------
  // Chem.AddHs appends, so the array is the given heavy atoms in their own order followed by
  // sum(GetTotalNumHs()) hydrogens -- the same array topomisc.h builds for MZ, summed the same
  // way. numpy's pairwise association is not decoration here: the terms are p/6 for integer p,
  // which is not dyadic for p not a multiple of 3.
  {
    int64_t nh_total = 0;
    for (int i = 0; i < n; ++i) nh_total += (int64_t)em.nH[i];
    const int64_t nh = (int64_t)n + nh_total;
    S.prop.resize(nh > 0 ? (size_t)nh : 1);
    for (int i = 0; i < n; ++i) S.prop[i] = (double)em.z[i] / chiwalk_tables::CARBON_Z;
    for (int64_t i = n; i < nh; ++i) S.prop[(size_t)i] = 1.0 / chiwalk_tables::CARBON_Z;
    out[C_SZ] = topomisc::npPairwiseSum(S.prop.data(), nh);
  }

  // ---- MAX<t> / MIN<t> -----------------------------------------------------------------
  // One pass over the atoms with the SAME typer aggregate() uses. `seen` is what makes the
  // empty case NaN rather than +/-inf or 0: it is mordred's `N_X = 0` test, read off the same
  // traversal instead of from a second one.
  {
    // Row index -> slot in the eight, so the inner loop over an atom's type tuple is a lookup
    // and not eight comparisons. -1 means "this type has no MAX/MIN column in this group".
    const int8_t *slotOf = typeSlots().slot;

    double mx[N_EXT], mn[N_EXT];
    bool seen[N_EXT];
    for (int t = 0; t < N_EXT; ++t) { seen[t] = false; mx[t] = 0.0; mn[t] = 0.0; }

    uint8_t hit[esttyper::MAX_TYPES];
    for (int i = 0; i < n; ++i) {
      const int k = esttyper::typeAtom(em, i, hit);
      if (k == 0) continue;
      const double v = estate[i];
      for (int q = 0; q < k; ++q) {
        const int t = slotOf[hit[q]];
        if (t < 0) continue;
        if (!seen[t]) { seen[t] = true; mx[t] = v; mn[t] = v; continue; }
        // CPython's max()/min(): replace only on a STRICT comparison.
        if (v > mx[t]) mx[t] = v;
        if (v < mn[t]) mn[t] = v;
      }
    }
    for (int t = 0; t < N_EXT; ++t) {
      out[C_MAX0 + t] = seen[t] ? mx[t] : NANV;
      out[C_MIN0 + t] = seen[t] ? mn[t] : NANV;
    }
  }

  // ---- SRW04 / SRW06 / SRW08 / SRW09 / SRW10 -------------------------------------------
  // topomisc::detail::walkTraces() is called, not copied. It wants a topomisc::Mol, which is
  // the same graph em already holds: `bu`/`bv` are the half-edges taken once each (u < v),
  // `start`/`nbr` the CSR verbatim. `z` is unread by walkTraces but is filled anyway so the
  // struct is never half-initialised.
  {
    int64_t tr[11] = {0}, sums[11] = {0};
    if (tr_in != nullptr) {
      for (int k = 0; k <= 10; ++k) tr[k] = tr_in[k];
    } else if (n > 0) {
      topomisc::Mol &g = S.wm;
      g.n = n;
      g.nh_total = 0;
      g.z.resize(n);
      for (int i = 0; i < n; ++i) g.z[i] = (int32_t)em.z[i];
      g.start.assign(em.start.begin(), em.start.end());
      g.nbr.assign(em.nbr.begin(), em.nbr.end());
      g.bu.clear();
      g.bv.clear();
      g.bu.reserve(em.nbr.size() / 2);
      g.bv.reserve(em.nbr.size() / 2);
      for (int i = 0; i < n; ++i)
        for (int e = em.start[i]; e < em.start[i + 1]; ++e)
          if (em.nbr[e] > i) { g.bu.push_back(i); g.bv.push_back(em.nbr[e]); }
      topomisc::detail::walkTraces(g, S.ws, tr, sums);
    }
    for (int s = 0; s < 5; ++s)
      out[C_SRW0 + s] = std::log((double)(tr[SRW_ORDER[s]] + 1));
  }
}

}  // namespace estate_ext

#endif  // HUME_ESTATE_EXT_H
