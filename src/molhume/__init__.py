"""Molecular descriptors and Morgan fingerprints computed from RDKit molecules.

Use featurize() to obtain a feature matrix and feature_names() for its column names."""
from __future__ import annotations

from typing import Iterable, Sequence

import warnings
import operator

import numpy as np

from . import _core
from ._columns import COLUMNS, N_COLS
from ._extract import Batch, extract, extract_pickles

__all__ = [
    # the public API
    "featurize", "feature_names", "ALL_COLUMNS", "N_ALL_COLS",
    "column_set", "COLUMN_SETS", "OPTIONAL_COLUMNS", "minimal_columns",
    # lower level: the (fp, X, names) form, and the 178-column block on its own
    "featurize_all", "featurize_all_from_mols", "featurize_blocks", "featurize_blocks_from_mols",
    "COLUMNS", "N_COLS", "FAMILY_OFFSETS", "RAW_FAMILY_OFFSETS",
]

assert _core.N_COLS == N_COLS, (
    f"extension emits {_core.N_COLS} columns, _columns.py names {N_COLS}"
)

_ALL_ROW_NAMES: tuple[str, ...] = COLUMNS + tuple(_core.all_column_names_tail_full())
#: Emittable columns that are not part of the deduplicated row and are APPENDED after it. Today
#: that is `qed` alone. They are last on purpose: appending costs no existing column its index,
#: where naming `qed` in place would have shifted every column above it. See OFF_QED in
#: bindings.cpp, and OPTIONAL_COLUMNS below for why it is in no named set.
APPENDED_COLUMNS: tuple[str, ...] = tuple(_core.APPENDED_COLUMNS)
ALL_COLUMNS: tuple[str, ...] = (tuple(_ALL_ROW_NAMES[i] for i in _core.EMIT_KEEP)
                                + APPENDED_COLUMNS)

OPTIONAL_COLUMNS: tuple[str, ...] = APPENDED_COLUMNS

PENDING_COLUMNS: tuple[str, ...] = ()


DUPLICATE_COLUMNS: tuple[str, ...] = tuple(
    sorted({n for n in ALL_COLUMNS if ALL_COLUMNS.count(n) > 1}))
N_ALL_COLS: int = _core.N_ALL_COLS
def _emitted_family_spans():
    keep = list(_core.EMIT_KEEP)
    raw = dict(_core.ALL_OFFSETS)
    # position in the emitted row for each raw index, plus the count of kept columns before it
    before = [0] * (len(_ALL_ROW_NAMES) + 1)
    kept = set(keep)
    n = 0
    for i in range(len(_ALL_ROW_NAMES)):
        before[i] = n
        if i in kept:
            n += 1
    before[len(_ALL_ROW_NAMES)] = n

    bounds = sorted((v, k) for k, v in raw.items() if isinstance(v, int) and k != "end")
    spans = {}
    for j, (start, name) in enumerate(bounds):
        stop = bounds[j + 1][0] if j + 1 < len(bounds) else raw.get("end", len(_ALL_ROW_NAMES))
        spans[name] = (before[start], before[min(stop, len(_ALL_ROW_NAMES))])
    # The appended columns sit after every family and belong to none of them, so they get spans
    # of their own -- one per column, named for the column. Without this they would be the only
    # emitted columns no family covers, and _COLUMN_FAMILY (which is what turns a selection into
    # a compute plan) is built by looking each column's family up.
    at = n
    for name in APPENDED_COLUMNS:
        spans[name] = (at, at + 1)
        at += 1
    return spans


#: ``{family: (start, stop)}`` into ALL_COLUMNS and into the descriptor block of `featurize`'s
#: output -- half-open, so ``ALL_COLUMNS[start:stop]`` is that family. Fingerprint bits are
#: appended after every family and are not covered here; use `feature_names` for those.
FAMILY_OFFSETS: dict = _emitted_family_spans()

#: The raw offsets into the 1,539-column row the extension computes internally, before the
#: deduplication filter. Almost nobody wants this; it is kept because `verify_*.py` and the
#: profiling tools reason about the pre-filter layout.
RAW_FAMILY_OFFSETS: dict = dict(_core.ALL_OFFSETS)

# `Phi` is computed in C++ as Kappa1 * Kappa2 / heavy-atom count, reading the two out of the
# block row rather than paying findAllPathsOfLengthN(mol, 2) a second time. The extension resolves
# those two by INDEX; the names live here, so this is the check that the index still points at the
# column it was written for. A reordered block tail fails at import naming what moved.
assert tuple(COLUMNS[i] for i in _core.BLOCK_KAPPA_COLS) == ("Kappa1", "Kappa2"), (
    f"the extension reads Phi's inputs from block columns {tuple(_core.BLOCK_KAPPA_COLS)}, "
    f"which _columns.py names {tuple(COLUMNS[i] for i in _core.BLOCK_KAPPA_COLS)}"
)

assert len(ALL_COLUMNS) == N_ALL_COLS, (
    f"extension emits {N_ALL_COLS} columns, {len(ALL_COLUMNS)} are named"
)


def _validate_batch_size(value):
    value = operator.index(value)
    if value <= 0:
        raise ValueError("batch_size must be a positive integer")
    return value


def featurize_blocks_from_mols(mols: Sequence, batch_size: int = 4096, reader: str = "pickle"):
    """Compute the 178 block descriptors for RDKit molecules.

    Returns (X, names). reader="pickle" uses the direct reader; reader="api" uses
    RDKit accessors. Both readers use the same C++ descriptor calculations."""
    batch_size = _validate_batch_size(batch_size)
    mols = list(mols)
    if not mols:
        return np.zeros((0, N_COLS), dtype=np.float64), COLUMNS
    if reader not in ("pickle", "api"):
        raise ValueError(f"reader must be 'pickle' or 'api', not {reader!r}")
    out = np.empty((len(mols), N_COLS), dtype=np.float64)
    for lo in range(0, len(mols), batch_size):
        chunk = mols[lo:lo + batch_size]
        # Per CHUNK, then shifted into batch coordinates: the extension indexes the chunk it was
        # handed and the caller counts from the start of the batch.
        if reader == "pickle":
            # `stereo=False`: the 182 blocks read neither potential-stereo array, and running the
            # perception for them would add 52 us/mol -- a third of this path's whole boundary --
            # to fill two arrays nothing downstream looks at.
            out[lo:lo + len(chunk)] = _core.blocks_from_pickles(
                extract_pickles(chunk, stereo=False).blobs)
        else:
            out[lo:lo + len(chunk)] = compute(extract(chunk, stereo=False))
    return out, COLUMNS


def featurize_blocks(smiles: Iterable[str], batch_size: int = 4096, reader: str = "pickle"):
    """Compute the 178 block descriptors from SMILES; return (X, names).

    Unparseable molecules raise ValueError."""
    from rdkit import Chem

    mols = []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            raise ValueError(f"could not parse SMILES at index {i}: {s!r}")
        mols.append(m)
    return featurize_blocks_from_mols(mols, batch_size=batch_size, reader=reader)


# ------------------------------------------------------------------------------------------
# SMILES -> ECFP + every column that has C++, in one place
# ------------------------------------------------------------------------------------------

def featurize_all_from_mols(mols: Sequence, batch_size: int = 4096, fp_radius: int = 4,
                            threads: int = 0, fingerprint: bool = True,
                            fp_size: int = 2048, optional=None, families=None, select=None,
                            errors_out=None):
    """Return (fingerprints, descriptors, names) for RDKit molecules.

    The descriptor matrix has N_ALL_COLS columns, including opt-in columns.
    A declined optional column is NaN without changing the schema.
    Use families and select only when discarding the columns they leave uncomputed.
    If errors_out is a list, append (index, kind, message) records and isolate failures
    by molecule; otherwise the first computation failure raises.
    threads=0 uses the available hardware threads; threads=1 runs serially."""
    from rdkit.Chem import rdFingerprintGenerator as rfg

    batch_size = _validate_batch_size(batch_size)
    mols = list(mols)
    if not mols:
        return (np.zeros((0, fp_size), dtype=np.uint8),
                np.zeros((0, N_ALL_COLS), dtype=np.float64), ALL_COLUMNS)
    # THE FINGERPRINT IS AN OUTPUT, NOT A DESCRIPTOR, AND IT IS NOT FREE. GetFingerprintAsNumPy
    # is 28.1 us/mol at the corpus median -- 10% of the whole call -- and it holds the GIL, so it
    # cannot be threaded the way the descriptor block now is. A caller who wants descriptors only
    # was paying for it. `fingerprint=False` returns a (n, 0) array in its place.
    gen = (rfg.GetMorganGenerator(radius=fp_radius, fpSize=fp_size, includeChirality=True)
           if fingerprint else None)
    fp = np.empty((len(mols), fp_size if fingerprint else 0), dtype=np.uint8)
    X = np.empty((len(mols), N_ALL_COLS), dtype=np.float64)
    for lo in range(0, len(mols), batch_size):
        chunk = mols[lo:lo + batch_size]
        # Per CHUNK, then shifted into batch coordinates: the extension indexes the chunk it was
        # handed and the caller counts from the start of the batch.
        _chunk_errors = [] if errors_out is not None else None
        p = extract_pickles(chunk, stereo=False)
        # `threads=0` is one worker per hardware thread. The row loop is embarrassingly
        # parallel -- disjoint output slices, shared const inputs, and the scratch that lives at
        # namespace scope in hume_blocks.h is already `static thread_local`. Measured 7.71x on 8
        # performance cores, with the output bit-identical to the serial path (0 differing cells
        # of 3,682,060). Pass threads=1 if the caller is already parallel and would oversubscribe.
        X[lo:lo + len(chunk)] = _core.all_from_pickles(
            p.blobs, p.rings.ring_moff, p.rings.ring_ptr, p.rings.ring_at, p.h_blobs,
            p.stereo_a, p.stereo_b, families=families, optional=optional, select=select,
            errors_out=(None if errors_out is None else _chunk_errors),
            threads=threads)
        if errors_out is not None:
            errors_out.extend((lo + i, kind, msg) for i, kind, msg in _chunk_errors)
        if fingerprint:
            for i, m in enumerate(chunk):
                fp[lo + i] = gen.GetFingerprintAsNumPy(m)
    return fp, X, ALL_COLUMNS


def featurize_all(smiles: Iterable[str], batch_size: int = 4096, fp_radius: int = 4,
                  fp_size: int = 2048, optional=None, threads: int = 0,
                  fingerprint: bool = True, families=None, select=None):
    """Compute fingerprints and all descriptors from SMILES; return (fp, X, names).

    Unparseable molecules raise ValueError."""
    from rdkit import Chem

    mols = []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            raise ValueError(f"could not parse SMILES at index {i}: {s!r}")
        mols.append(m)
    return featurize_all_from_mols(mols, batch_size=batch_size, fp_radius=fp_radius,
                                   fingerprint=fingerprint, families=families, select=select,
                                   fp_size=fp_size, optional=optional, threads=threads)


def compute(batch: Batch) -> np.ndarray:
    """Run the C++ blocks over an already-extracted Batch. The boundary, and only the boundary."""
    return _core.blocks(batch.atom_off, batch.bond_off, batch.chg_ok, batch.atom_i,
                        batch.atom_d, batch.bond_i, batch.bond_s, batch.bond_d)


# ==========================================================================================
# THE PUBLIC ENTRY POINT
# ==========================================================================================

#: Descriptors that are ours rather than RDKit's or Mordred's. Loaded lazily from the column
#: list so it cannot drift from what the extension actually emits.
def _additional_names():
    global _ADDITIONAL
    try:
        return _ADDITIONAL
    except NameError:
        pass
    from ._additional import ADDITIONAL_COLUMNS
    _ADDITIONAL = tuple(c for c in ADDITIONAL_COLUMNS if c in set(ALL_COLUMNS))
    return _ADDITIONAL


class _Unset:
    """Sentinel for `standardize`, so an explicit 'none' can be told apart from an unset one.

    The choice of what molecule the descriptors describe is the caller's, and getting it silently
    wrong is expensive. Leaving it unset behaves as 'none' and warns once; passing 'none' is a
    decision and is silent.
    """

    def __repr__(self):
        return "<unset>"


_UNSET = _Unset()
_STANDARDIZE_WARNED = False


def _standardize_mols(mols, how):
    """Apply the caller's standardization choice. Returns a new list; never mutates the input."""
    global _STANDARDIZE_WARNED
    from rdkit import Chem

    if callable(how):
        return [None if m is None else how(m) for m in mols]
    if isinstance(how, _Unset):
        how = "none"
        if not _STANDARDIZE_WARNED:
            _STANDARDIZE_WARNED = True
            warnings.warn(
                "standardize='none': molecules are featurized exactly as supplied. Descriptors "
                "are computed on the graph you hand them, so a salt, a tautomer and a charge "
                "state are different molecules here. Pass standardize='canonical' for a SMILES "
                "round-trip, 'cleanup' for RDKit MolStandardize (normalize, largest fragment, "
                "uncharge), or a callable of your own. Passing standardize='none' explicitly "
                "makes that the decision and silences this.",
                UserWarning, stacklevel=3)
        return list(mols)
    if how == "none":
        return list(mols)
    if how == "canonical":
        out = []
        for m in mols:
            if m is None:
                out.append(None); continue
            r = Chem.MolFromSmiles(Chem.MolToSmiles(m))
            out.append(r if r is not None else m)
        return out
    if how == "cleanup":
        try:
            from rdkit.Chem.MolStandardize import rdMolStandardize
        except ImportError as e:
            raise RuntimeError(
                "standardize='cleanup' needs rdkit.Chem.MolStandardize, which this rdkit build "
                "does not provide. Use standardize='canonical', or pass a callable."
            ) from e
        norm = rdMolStandardize.Normalizer()
        frag = rdMolStandardize.LargestFragmentChooser()
        unch = rdMolStandardize.Uncharger()
        out = []
        for m in mols:
            if m is None:
                out.append(None); continue
            try:
                out.append(unch.uncharge(frag.choose(norm.normalize(m))))
            except Exception:
                out.append(m)
        return out
    raise ValueError(
        f"standardize={how!r} is not a choice. Use 'none' (featurize as supplied), "
        "'canonical' (SMILES round-trip), 'cleanup' (RDKit MolStandardize), or a callable "
        "taking and returning an rdkit Mol.")


#: The family that owns each emitted column, as a tuple parallel to ALL_COLUMNS. Built from
#: FAMILY_OFFSETS, which tiles the emitted row exactly -- every column belongs to exactly one
#: family, and the test suite asserts that rather than assuming it. This is what turns a column
#: selection into a compute plan.
_COLUMN_FAMILY: tuple = tuple(
    next(f for f, (a, b) in FAMILY_OFFSETS.items() if a <= i < b)
    for i in range(len(ALL_COLUMNS)))


#: The three named column sets. Values are resolved lazily because `minimal` lives in a generated
#: module and `full_no_new` needs the additional-descriptor list, and neither is worth importing
#: for a caller who only ever asks for `full`.
COLUMN_SETS: tuple[str, ...] = ("full", "default", "small", "minimal", "full_no_new")

#: SHORT NAME -> VERSIONED SPEC. From 1.0.0 this mapping is frozen: a short name will not be
#: repointed again. Before 1.0.0 it moved five times, which is why the versioned names exist.
_SHORT = {"default": "default-v2", "small": "small-v1", "minimal": "minimal-v3"}

#: Versioned specs are contracts and are frozen forever, including the two deprecated names from
#: before 1.0.0 -- `minimal-v2` is the same 622 columns as `default-v2`, `default-v1` the same
#: 408 as `small-v1`. Anything pinned to those keeps getting exactly the columns it got.
_VERSIONED = {"default-v2": "DEFAULT_V2_COLUMNS", "small-v1": "SMALL_V1_COLUMNS",
              "minimal-v3": "MINIMAL_V3_COLUMNS",
              "minimal-v2": "MINIMAL_V2_ALIAS", "default-v1": "DEFAULT_V1_ALIAS"}

#: Short names whose meaning changed at 1.0.0, warned once each. `default` was 408 in 0.10.0 and
#: is 622 here; `minimal` was 622 up to 0.9.2 and is 256 here.
_MOVED_AT_1_0 = {
    "default": "was 408 columns in 0.10.0 and is 622 here -- the safest set, and the only one "
               "that beats the full set on held-out data. The 408 set is now columns='small' "
               "(spec small-v1), and columns='default-v1' still returns it.",
    "minimal": "was 622 columns in 0.4.0-0.9.2 and is 256 here. 256 is NOT free: about 2.5% on "
               "classification against the full set. The 622 set is now columns='default' "
               "(spec default-v2), and columns='minimal-v2' still returns it.",
}
_MEANING_WARNED: set = set()


def column_set(name: str, *, extra=()) -> tuple:
    """The names in one of the three predefined sets, in ALL_COLUMNS order.

        molhume.featurize(smiles, columns="minimal")     # the default
        molhume.column_set("minimal")                    # the same names, to inspect

    ``minimal``
        622 columns. The reduced set, and what `featurize` emits unless told otherwise. A SET,
        not a ranking: a column was removed only for being the same physical quantity in
        different units, already carried by the ECFP that ships alongside, or an exact
        arithmetic identity of columns that remain. See docs/selection/HUME_Minimal_definition.md.
    ``full_no_new``
        1,109 columns. Everything RDKit or Mordred already defines -- the full set minus the 160
        descriptors that are ours. This is the arm to use when the question is "what do the new
        descriptors add", and it is the only honest baseline for that comparison.
    ``full``
        1,269 columns. Every descriptor -- but NOT `qed`, which is in `OPTIONAL_COLUMNS` and
        costs 69.3 us/mol on its own. `full` means every descriptor, not every possible expense.

    `extra` appends optional columns to whichever set you picked::

        molhume.featurize(smiles, columns=molhume.column_set("full", extra=["qed"]))

    It is the only thing `extra` is for; anything else belongs in a plain list of names.
    """
    if extra:
        bad = [c for c in extra if c not in OPTIONAL_COLUMNS]
        if bad:
            raise ValueError(
                f"column_set(extra={list(extra)!r}) names {len(bad)} column(s) that are not "
                f"optional: {bad[:6]}. `extra` exists only to opt into {list(OPTIONAL_COLUMNS)}, "
                "which are the columns held out of every set for cost. To add an ordinary "
                "column to a set, build the list yourself: "
                "list(molhume.column_set('minimal')) + ['TPSA'].")
        base = column_set(name)
        seen = set(base)
        return base + tuple(c for c in extra if c not in seen)
    from . import _minimal
    if name in _VERSIONED:
        return getattr(_minimal, _VERSIONED[name])
    if name == "full":
        return tuple(c for c in ALL_COLUMNS if c not in set(OPTIONAL_COLUMNS))
    if name in _SHORT:
        # LOUD, ONCE PER NAME. Silence is how two callers end up disagreeing about a cached
        # feature matrix, and these two names moved at 1.0.0.
        if name in _MOVED_AT_1_0 and name not in _MEANING_WARNED:
            _MEANING_WARNED.add(name)
            warnings.warn(
                f"columns={name!r} {_MOVED_AT_1_0[name]} Short names are frozen from 1.0.0; pin "
                "a versioned name if you need certainty across releases.",
                UserWarning, stacklevel=3)
        return getattr(_minimal, _VERSIONED[_SHORT[name]])
    if name == "full_no_new":
        drop = set(_additional_names()) | set(OPTIONAL_COLUMNS)
        return tuple(c for c in ALL_COLUMNS if c not in drop)
    raise ValueError(
        f"column_set({name!r}) is not a set this build carries. The short names are 'full' "
        "(1,269), 'default' (622, the safest -- it beats the full set on held-out data), 'small' "
        "(408, free and the cheapest to compute), 'minimal' (256, about 2.5% worse on "
        "classification) and 'full_no_new' (1,109, everything RDKit or Mordred already defines). "
        "Short names are frozen from 1.0.0; the versioned names 'default-v2', 'small-v1' and "
        "'minimal-v3' are frozen forever, as are the pre-1.0.0 'minimal-v2' (= default-v2) and "
        "'default-v1' (= small-v1). None includes `qed`, which is opt-in: "
        "column_set('full', extra=['qed']). For anything else pass a list of names; "
        "molhume.ALL_COLUMNS lists every one.")


def _resolve_columns(columns):
    """-> (index array into ALL_COLUMNS or None, names). `None` index means "emit everything".

    `columns` is a set name or a sequence of names. A sequence fixes the output ORDER: the caller
    gets the columns they asked for, in the order they asked for them.
    """
    if isinstance(columns, str):
        names = column_set(columns)
        pos = {c: i for i, c in enumerate(ALL_COLUMNS)}
        return np.asarray([pos[c] for c in names], dtype=np.intp), tuple(names)

    if columns is None:
        raise ValueError(
            "columns=None is no longer how you ask for everything -- it was ambiguous once the "
            "default stopped being the full set. Pass columns='full' for all 1,269 columns, "
            "'full_no_new' for the 1,109 that are not ours, 'minimal' for the 622-column default, "
            "or a list of column names.")

    try:
        want_in = list(columns)
    except TypeError as e:
        raise TypeError(
            f"columns must be one of {COLUMN_SETS} or a sequence of column names, not "
            f"{type(columns).__name__}.") from e
    if not want_in:
        raise ValueError("columns is an empty sequence, which selects no descriptors at all.")

    pos = {c: i for i, c in enumerate(ALL_COLUMNS)}
    want, seen, dup = [], set(), []
    for c in want_in:
        if not isinstance(c, str):
            raise TypeError(
                f"columns contains a {type(c).__name__} ({c!r}); it takes column NAMES. If you "
                f"meant a predefined set, pass one of {COLUMN_SETS} as a string.")
        if c in seen:
            dup.append(c); continue
        seen.add(c); want.append(c)
    if dup:
        warnings.warn(
            f"columns repeated {len(dup)} name(s), e.g. {dup[:4]}; each is emitted once.",
            UserWarning, stacklevel=3)
    missing = [c for c in want if c not in pos]
    if missing:
        hint = ""
        if any(m in ("Ipc", "Log2Ipc") for m in missing):
            hint = (" `Ipc` and `Log2Ipc` are computed by the extension but are NOT among the "
                    "emitted columns -- the deduplication dropped their slots, and they have no "
                    "name in the output row. (`qed` was in the same position until 0.8.0, which "
                    "appended it; it is emittable now, by name or via "
                    "column_set(..., extra=['qed']).)")
        raise ValueError(
            f"columns names {len(missing)} descriptor(s) this build does not emit: "
            f"{missing[:8]}{' ...' if len(missing) > 8 else ''}.{hint} "
            f"molhume.ALL_COLUMNS lists all {len(ALL_COLUMNS)} available names, and "
            f"molhume.column_set(...) gives the three predefined ones.")
    return np.asarray([pos[c] for c in want], dtype=np.intp), tuple(want)


def _compute_plan(idx):
    """-> (families, optional, select) for a column selection: what the extension must compute.

    ONLY COMPUTE WHAT IS EMITTED. A family none of whose columns were asked for is not computed
    at all, and `AvgIpc` -- 64.6 us/mol on its own -- is computed only when it is selected.

    THE SAFETY ARGUMENT IS A TEST, NOT THIS FUNCTION. Families are not independent: constit reads
    vsa's and frag's output out of the row, counts reads constit's, spectral needs the H-added
    Gasteiger charges. `family_mask()` in bindings.cpp forces those dependencies on, and a family
    left out writes ZEROS rather than NaN -- so an incomplete dependency list is a finite,
    plausible, wrong descriptor with no symptom. That list WAS incomplete: F_SPECTRAL was missing
    from F_NEEDS_H and BCUTc-1h/-1l came out wrong under gating. tests/test_families.py now
    compares every family, and every predefined set, against the ungated run cell for cell.
    """
    if idx is None:
        return None, ("AvgIpc",), None
    fams = sorted({_COLUMN_FAMILY[i] for i in idx.tolist()})
    # `qed` is its own pseudo-family in FAMILY_OFFSETS -- it belongs to none of the nineteen --
    # but the extension computes it inside `constit`, off the fragment matcher, and knows it by
    # the OPT_QED switch rather than by a family name. Translate here: family_mask() would
    # throw on "qed", and constit forces vsa / ringcount / frag on for the matcher.
    want_qed = "qed" in fams
    if want_qed:
        fams = sorted(set(fams) - {"qed"} | {"constit", "frag"})
    avgipc = ALL_COLUMNS.index("AvgIpc")
    # `select` is the per-column mask. Only the spectral family reads it -- see the note in
    # bindings.cpp -- and an uncomputed spectral slot is NaN rather than zero, which is what
    # makes a per-column plan safe there and a per-family one the limit everywhere else.
    select = np.zeros(len(ALL_COLUMNS), dtype=bool)
    select[idx] = True
    opt = (("AvgIpc",) if avgipc in idx else ()) + (("qed",) if want_qed else ())
    return fams, opt, select


def feature_names(*, columns="default", fingerprint: bool = True,
                  fp_size: int = 2048) -> tuple:
    """Return column names in the order emitted by featurize().

    Pass the same columns, fingerprint and fp_size arguments to both functions."""
    _, names = _resolve_columns(columns)
    if fingerprint:
        if int(fp_size) <= 0:
            raise ValueError(f"fp_size must be positive, got {fp_size!r}")
        names = names + tuple(f"ECFP_{i}" for i in range(int(fp_size)))
    return names


def minimal_columns(spec: str = "minimal-v2") -> tuple:
    """Return a frozen reduced column set.

    The compatibility default, minimal-v2, has 622 descriptors and equals default-v2.
    Use column_set("minimal") for the current 256-descriptor minimal set."""
    from . import _minimal
    if spec == "minimal-v1":
        raise ValueError(
            "minimal-v1 is withdrawn. It was an ordering derived by rank-revealing QR on a "
            "linear-recoverability criterion -- a column could go if the kept ones could rebuild "
            "it linearly. No consumer works that way: a depth-6 tree cannot split on a linear "
            "combination, and neither a deeper tree nor an MLP recovered the loss when it was "
            "tested. Use minimal-v2, which is a set rather than a ranking and drops columns only "
            "for being the same quantity in different units, already present in the output, or "
            "an exact identity. See docs/selection/HUME_Minimal_definition.md.")
    if spec != "minimal-v2":
        raise ValueError(
            f"spec={spec!r} is not a spec this build carries. The only one is 'minimal-v2'; a "
            "spec is a frozen contract, so new ones are added rather than edited.")
    return _minimal.MINIMAL_COLUMNS


def _removed_kwarg(removed):
    """Raise on a keyword `featurize` used to take. Silence here would be a wrong answer."""
    msgs = {
        "additional_descriptors":
            "additional_descriptors= was removed in 0.7.0. It is now a column set: pass "
            "columns='full_no_new' for what additional_descriptors=False used to mean (the 1,109 "
            "columns RDKit or Mordred already define) and columns='full' for what True meant. "
            "The behavior is not identical and the difference is the point -- the old flag "
            "narrowed the output of a full run, the new one narrows the run.",
        "optional":
            "optional= was removed from featurize() in 0.7.0, because what is computed is now "
            "derived from `columns`. 'AvgIpc' is computed when you select it and not otherwise. "
            "'qed' was never reachable: the extension could compute it, at 69.3 us/mol -- the "
            "most expensive column in the suite -- but the deduplication dropped its output slot, "
            "so it has no name in ALL_COLUMNS and was written nowhere. Paying for it was a pure "
            "loss and that is why the knob is gone rather than rewired. featurize_all_from_mols() "
            "still takes `optional` if you want the raw switch.",
    }
    bad = sorted(removed)
    lines = [msgs.get(k, f"{k}= is not a featurize() keyword.") for k in bad]
    raise TypeError("featurize(): " + " ".join(lines))


def featurize(smiles: Iterable, *, columns="default", standardize=_UNSET, threads: int = 0,
              fingerprint: bool = True, fp_radius: int = 4, fp_size: int = 2048,
              on_error: str = "nan", dtype=np.float64, batch_size: int = 4096,
              **removed) -> np.ndarray:
    """Return an (n_molecules, n_features) NumPy array for SMILES or RDKit molecules.

    columns selects default (622), small (408), minimal (256), full_no_new (1,109),
    full (1,269), a frozen versioned set, or an ordered list of descriptor names.
    By default, 2,048 Morgan fingerprint bits follow the descriptors; disable them
    with fingerprint=False. fp_radius is the Morgan radius, not diameter.

    standardize controls molecule preparation: "none", "canonical", "cleanup",
    or a callable accepting and returning an RDKit molecule. Omission warns once.
    on_error="nan" preserves failed rows as NaN; "raise" reports the first error;
    "skip" removes failed rows. dtype controls the output NumPy dtype.

    threads=0 uses available hardware threads. batch_size must be positive.
    Use feature_names() with matching column and fingerprint options for labels."""
    from rdkit import Chem

    if removed:
        _removed_kwarg(removed)
    if on_error not in ("nan", "raise", "skip"):
        raise ValueError(
            f"on_error={on_error!r} is not a choice. Use 'nan' (keep the row, fill with NaN), "
            "'raise', or 'skip' (drop the row, so the output no longer aligns with the input).")

    items = list(smiles)
    mols, bad = [], []
    for i, s in enumerate(items):
        if s is None:
            m = None
        elif isinstance(s, str):
            m = Chem.MolFromSmiles(s)
        elif isinstance(s, Chem.Mol):
            m = s
        else:
            raise TypeError(
                f"item {i} is a {type(s).__name__}; featurize takes SMILES strings or rdkit "
                "Mol objects.")
        if m is not None and m.GetNumAtoms() == 0:
            m = None
            if on_error == "raise":
                raise ValueError(
                    f"molecule at index {i} has no atoms: {s!r}. Chem.MolFromSmiles returns an "
                    "empty Mol rather than None for an empty or whitespace-only SMILES, so this "
                    "is not a parse failure RDKit reports -- but there is nothing to describe.")
        if m is None:
            bad.append(i)
            if on_error == "raise":
                raise ValueError(f"could not parse SMILES at index {i}: {s!r}")
        mols.append(m)
    if bad:
        warnings.warn(
            f"{len(bad)} of {len(items)} SMILES did not parse "
            f"(first at index {bad[0]}: {items[bad[0]]!r}); "
            + ("their rows are NaN and the output still aligns with the input."
               if on_error == "nan" else
               "their rows were dropped, so the output no longer aligns with the input."),
            UserWarning, stacklevel=2)

    mols = _standardize_mols(mols, standardize)
    keep_rows = [i for i, m in enumerate(mols) if m is not None]
    good = [mols[i] for i in keep_rows]

    # RESOLVE FIRST, COMPUTE SECOND. The selection decides the compute plan, so a bad `columns`
    # raises before any molecule is featurized rather than after.
    idx, names = _resolve_columns(columns)
    families, optional, select = _compute_plan(idx)

    # EVERY MOLECULE IS ISOLATED, WHATEVER on_error SAYS, and `on_error` then decides what to do
    # with the ones that failed. Before 0.9.0 the descriptor code could throw straight out of the
    # batch -- or, at three sites in the fragment matcher, kill the process outright -- so
    # on_error="nan" was a promise the library could not keep: one molecule in ~35M took the
    # whole job with it. Isolating first and deciding second is what makes the contract real.
    compute_errors: list = []
    fp_g, X_g, _ = featurize_all_from_mols(
        good, batch_size=batch_size, fp_radius=fp_radius, fp_size=fp_size,
        families=families, optional=optional, select=select, threads=threads,
        fingerprint=fingerprint, errors_out=compute_errors)

    degraded = [(keep_rows[i], msg) for i, kind, msg in compute_errors if kind == "columns"]
    compute_errors = [(i, msg) for i, kind, msg in compute_errors if kind == "row"]
    if degraded:
        warnings.warn(
            f"{len(degraded)} of {len(items)} molecules have some columns that could not be "
            f"computed; every other column of those rows is exact. First at index "
            f"{degraded[0][0]}: {degraded[0][1]}",
            UserWarning, stacklevel=2)

    if compute_errors:
        # Back into the caller's coordinates: `good` is the parsed subset, `keep_rows` maps it
        # to the input. An index the caller cannot look up is not a useful error message.
        failed = [(keep_rows[i], msg) for i, msg in compute_errors]
        first_i, first_msg = failed[0]
        # TRUNCATED. The molecule that triggered this in practice was a 600-character chain,
        # and an error message that quotes it in full buries its own explanation.
        src = items[first_i]
        if isinstance(src, str):
            shown = src if len(src) <= 60 else src[:57] + "..."
            where = f"index {first_i} ({shown!r}, {len(src)} chars)"
        else:
            where = f"index {first_i}"
        if on_error == "raise":
            raise RuntimeError(
                f"{len(failed)} of {len(items)} molecules could not be featurized. First at "
                f"{where}: {first_msg} -- pass on_error='nan' to get a NaN row for these and "
                "keep the rest of the batch, or on_error='skip' to drop them.")
        warnings.warn(
            f"{len(failed)} of {len(items)} molecules could not be featurized and are "
            + ("NaN rows; the output still aligns with the input. "
               if on_error == "nan" else
               "dropped, so the output no longer aligns with the input. ")
            + f"First at {where}: {first_msg}",
            UserWarning, stacklevel=2)
        if on_error == "skip":
            drop = {i for i, _ in compute_errors}
            sel = [i for i in range(len(good)) if i not in drop]
            X_g, fp_g = X_g[sel], fp_g[sel]
            keep_rows = [keep_rows[i] for i in sel]

    if idx is not None:
        X_g = X_g[:, idx]
    if fingerprint:
        X_g = np.hstack([X_g.astype(dtype, copy=False), fp_g.astype(dtype, copy=False)])
    else:
        X_g = X_g.astype(dtype, copy=False)

    if on_error == "skip" or not bad:
        return np.ascontiguousarray(X_g, dtype=dtype)
    X = np.full((len(items), X_g.shape[1]), np.nan, dtype=dtype)
    if keep_rows:
        X[keep_rows] = X_g
    return X
