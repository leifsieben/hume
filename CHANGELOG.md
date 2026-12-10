# Changelog

## Unreleased

- Focus the repository on the library, tests, packaging and user documentation. Research and
  paper assets are preserved on `archive/research-2026-12-10`.
- Move required C++ headers into the source tree and shorten historical implementation notes.
- Fix the block API's undefined-variable error and reject non-positive batch sizes.
- The development default Morgan radius is 4; the 1.0.x release line uses radius 3.

## 1.0.2 — 2026-12-10

Remove the MolPickler format-version allowlist and the preliminary version probe. New RDKit
releases are no longer rejected solely for changing the header version. Existing bounds, tag
and structural checks remain. No descriptor definitions, column sets or fingerprint defaults
change in this patch. The arbitrary future RDKit upper bound is removed.

Verified with RDKit 2026.9.3 on Python 3.15 (154 tests pass), and RDKit 2025.9.2 on
Python 3.14 (156 tests pass). The current reader matches all eight API-extracted boundary
arrays and block outputs on the 200-molecule fixture. CI covers reference and latest RDKit.
Python 3.15 wheels are now built for platforms where RDKit supplies them.

## 1.0.1 — 2026-09-10

**Documentation only. No code changed; the extension module is byte-identical to 1.0.0.**

The 1.0.0 rename left the README describing the old naming in four places, and the README is what
PyPI serves as the project description.

* **A code example that returned the wrong set.** The section headed "The minimal set" described
  the 622-column set and then showed `featurize(smiles, columns="minimal")`. From 1.0.0 that call
  returns 256 columns and warns. Anyone following the README got a set they had not asked for. The
  section is now "The default set", names `default-v2` and `minimal-v2` as the ways to pin it, and
  says plainly that `columns="minimal"` is a different, 256-column set.
* **A timing row under the wrong name.** The family-gating table credited `minimal` with 762
  us/mol against 918 ungated. That measurement is of the 622-column set, which is `default`.
* **A path that no longer exists.** `results/hume_default_408.txt` was renamed at 1.0.0; the file
  is `results/hume_small_408.txt`. All three column lists are now named.
* **A gating claim that was too narrow.** The README credited `minimal` alone with needing none of
  `autocorr`, `eta` or `pathcount`. All three reduced sets skip exactly those three families —
  which is also why `minimal` is not cheaper to compute than `small`, since 256 columns touch
  every family 408 does.

`docs/API.md` described `columns` as taking three named answers; it takes five.

The maintainer contact in the package metadata is now the institutional address
(`leif.sieben@chem.ox.ac.uk`), matching the paper.

Verified against the built package rather than by reading: every `columns=` example in the README
returns the count its comment claims, and every `results/` path cited across README, METHODS.md
and docs/ exists.

Verified against RDKit 2025.9.2, unchanged from 1.0.0. The dependency range is untouched.

## 1.0.0 — 2026-09-07

**The short names stop moving.** That is what the version number is for.

| name | versioned | cols | held out on 33 tasks, vs the full 1,269 |
| --- | --- | ---: | --- |
| `full` | — | 1,269 | the reference |
| **`default`** | `default-v2` | **622** | **−1.17%**, 95% CI [−1.71, −0.30], p = 0.001 — it *beats* the full set |
| `small` | `small-v1` | 408 | +0.30%, CI [−1.13, +0.80], p = 0.711 — free, and cheapest to compute |
| `minimal` | `minimal-v3` | 256 | +1.47%, CI [−1.16, +1.90]; +2.49% on classification |
| `full_no_new` | — | 1,109 | everything RDKit or Mordred already defines |

`featurize(smiles)` returns the 622-column `default`. It is the default because it is the safest
option available, not the smallest: on held-out data it is the only set that is *better* than
computing all 1,269.

### Short names are frozen; versioned names were always the contract

Before 1.0.0 a short name moved five times — `minimal` meant 550 columns in 0.4.0, 612 in 0.5.0,
622 in 0.6.0–0.9.2 and 256 in 0.10.0; `default` meant 408 for the single release 0.10.0. Every
move had a reason and none was worth the confusion.

From 1.0.0 the short names are fixed. The versioned names are frozen **forever**, including the
two from before this release: `minimal-v2` is the same 622 columns as `default-v2`, and
`default-v1` the same 408 as `small-v1`. Anything pinned to those keeps getting exactly what it
got. `columns="default"` and `columns="minimal"` each warn once that their meaning changed here.

### `minimal` is not cheaper to compute than `small`

122.4 against 116.7 us/mol on c7i.4xlarge at N=10⁶ — 256 columns are *slower* than 408. Compute
is gated per descriptor family and 256 touches every family 408 does, so dropping columns inside
a family saves nothing. Its benefit is fewer columns downstream, not less work. Use `small` for
speed.

### How the sets were chosen

`docs/selection/HUME_N_PREREGISTRATION.md`, whose stopping rule was committed before any result
existed. Selection ran on 81 tasks; the 33 Figure C tasks were held out from the first line and
read once. The rule chose a 200-column set and the held-out gate **rejected** it — its confidence
interval excluded zero, and classification cost 4.5% against a 1.75% noise ceiling. That
rejection is why `small` is 408 and not 200.

### Repository

106 root-level files down to 10. Process scaffolding written for coding agents is deleted; the
Python reference implementations and the exactness scripts are in `verification/`; one-off
analyses are in `research/` behind a README saying they are unmaintained. The pip sdist is
unchanged — it ships only build inputs plus README, CHANGELOG, LICENSE and METHODS.

## 0.10.0 — 2026-09-06

**Two new specs, chosen under a pre-registered rule and evaluated once on held-out data.**

| name | versioned | cols | held-out vs HUME_full (1,269) |
| --- | --- | ---: | --- |
| `default` | `default-v1` | **408** | **+0.30%**, 95% CI [−1.13, +0.80], p = 0.711; −0.07% on classification |
| `minimal` | `minimal-v3` | **256** | +1.47%, CI [−1.16, +1.90]; **+2.49% on classification** |
| — | `minimal-v2` | 622 | −1.17%, CI [−1.71, −0.30], p = 0.001 — *better* than HUME_full |

**`default` is the new default.** `featurize(smiles)` now returns 408 descriptors.

### `minimal` NOW MEANS 256 COLUMNS. IT MEANT 622 IN 0.4.0–0.9.2.

That is the **fourth** time this short name has changed contents, and it is the last. Passing
`columns="minimal"` warns once, naming the change and the replacements. The old set has **not**
moved — it is `columns="minimal-v2"`, frozen, and `minimal_columns()` still returns it.

**Short names are pointers; versioned names are contracts.** Pin `default-v1`, `minimal-v3` or
`minimal-v2` if the set must not move under you, or read `results/hume_default_408.txt` /
`results/hume_minimal_256.txt`, which the test suite checks against the package so they cannot
drift.

### `minimal` (256) is NOT free, and the name does not say so

`default` is free; `minimal` is a deliberate trade. Held out, its overall CI includes zero — so
there is no *demonstrated* overall cost — but classification carries a CI upper bound of +3.32%
against a +1.75% noise ceiling. Use it when the token budget is worth about 2.5% on
classification tasks, and `default` otherwise.

### How they were chosen

`docs/selection/HUME_N_PREREGISTRATION.md`, committed before any result existed. 81 selection panels (tox21,
sider, toxcast, ADME); the 33 Figure C panels held out from the first line and read once.

The rule chose **200**, and the held-out gate **rejected it** — its 95% CI on Figure C excludes
zero (+0.14% to +2.62%), and classification reached +4.51% against a +1.75% ceiling. 210 and 256
failed the same gate. Only the 408-column pool passed, so that is what `default` is.

The selection panel could not see the cost: its median fold noise is 6.59% against 2–5% on
Figure C, so a real ~1.3% penalty sat inside its resolution. Expanding the panel from 33 to 81
bought classification breadth and lost precision. **Without the pre-registered held-out gate this
release would have shipped a 200-column default.**

Selection is nonetheless doing real work: the 200 chosen columns beat 200 random ones by 2.72
percentage points, worse on 8 of 33, p = 0.0000. They are far better than arbitrary columns —
just not as good as 408.

## 0.9.2 — 2026-09-03

**`BalabanJ` returned `+inf` on any disconnected, acyclic molecule.** Salts, solvates and
counterions with an acyclic parent — `CN.Cl`, `CCO.[Na+]`, `CC(=O)[O-].[Na+]` — all of them.

RDKit's `GraphDescriptors.py` ends:

```python
if mu + 1 != 0:  J = float(q) / float(mu + 1) * sum_
else:            J = 0
```

`mu = bonds - atoms + 1`, so `mu + 1 == 0` means `bonds == atoms - 2`: two fragments with no ring
between them. HUME had the formula and not the guard, so it divided by zero. Both Balaban
variants (RDKit-weighted and the Mordred unweighted one) now match RDKit exactly, including the
disconnected-with-rings cases that were already correct.

An `inf` in a feature matrix is not a bad number, it is a number that breaks whatever consumes
it, so this was worth a release on its own.

**Why verification missed it.** The exactness corpus is standardised and desalted: **0 of 300,000
curated molecules reach the guard**. It fires constantly on real dirty input. Found by fuzzing
1.22M adversarial SMILES — mutated real molecules and constructed shapes — not by the corpus.

### The fuzz run

1,220,734 SMILES through `featurize`, in 49 isolated subprocesses so that a crash names the
molecule instead of losing the run. **No crashes and no hangs.** Statistics over the 1,121,659
rows that produced values:

| finding | detail |
| --- | --- |
| `inf` values | `BalabanJ` (fixed here); `SpAbs_DzZ` / `SM1_DzZ` on a lone `*`, which **matches Mordred**, checked against it directly |
| constant columns | none |
| all-NaN columns | none |
| NaN in over half the rows | `MDEC-11` (59.0%), `MDEN-22` (51.3%) |
| zero in over 99.9% | `n5FHRing`, `n5FRing`, `fr_benzodiazepine`, `TATS4` |
| largest magnitude | `WPath`, 2.3e12 |

Per-molecule failures, all correctly isolated to a NaN row rather than killing a batch: constit's
Kekule reconstruction (two distinct messages), the fragment-matcher truncation bound, and an
E-state guard on a bare hydrogen atom.

The harness is in `tools/fuzz/`.

## 0.9.1 — 2026-09-03

**An empty SMILES segfaulted the process. Fixed.** This is a different bug from the one 0.9.0
fixed, and 0.9.0 did not touch it — reported against 0.8.0 and still reproducible on 0.9.0.

`Chem.MolFromSmiles("")` **does not return None.** It returns a valid `Mol` with zero atoms, so
an empty or whitespace-only string in a SMILES column passed every parse check and reached code
that indexes atom 0 unconditionally. The result was a SIGSEGV: not an exception, not a NaN row,
the whole process gone, and no `on_error` setting could help. Only `n == 0` is affected; every
one-atom molecule was always fine.

Guarded in two places, deliberately:

- **`bindings.cpp`** rejects a zero-atom molecule at both entry points into the descriptor code,
  so a direct caller gets an exception rather than a signal.
- **`featurize`** catches it at parse time, so an empty SMILES is the same *kind* of failure as
  an unparseable one: a NaN row under `on_error="nan"`, dropped under `"skip"`, and a
  **`ValueError`** under `"raise"`. Without this it would have raised `RuntimeError` from the
  compute stage, and a caller catching `ValueError` for bad SMILES would have missed exactly
  this case.

Throwing rather than emitting zeros is deliberate: an empty SMILES in a dataset is a defect the
caller wants told about, and a row of plausible zeros is one a model would train on.

## 0.9.0 — 2026-09-02

**One molecule could kill the process. `on_error="nan"` could not save you, and at three sites
nothing could.**

Reported from a 35M-molecule run: roughly one molecule in 35M ended the job, and any batch
containing it died. Two independent defects, both fixed.

### `std::abort()` in a library

`frag_matcher.h` called `std::abort()` at three sites — a hard process kill. It cannot be caught
from Python, so `on_error="nan"` was a promise the library had no way to keep; there was no
exception, no molecule index, and every other molecule in the process died with it.

The load-bearing site is the 1000-embedding bound. RDKit's `GetSubstructMatches` defaults to
`maxMatches=1000` and truncates **before** uniquifying, so past that bound RDKit's own count is
order-dependent and agreeing with it is not possible. That reasoning is right and is kept — the
mechanism was wrong. All three now throw. The measured maximum on `cpp/hard.smi` was 180, a 5.5x
margin; an unbranched chain of about 600 carbons goes straight through it, which is the
reproducer now in the test suite.

### The blast radius was a shard, not a row

The row loop caught exceptions per **worker**, so one bad molecule discarded every molecule in
that thread's chunk and then rethrew, taking the whole call with it. `all_row` throws on more
than a hundred contract violations, several per-molecule and reachable from real input —
constit's Kekule reconstruction, infocontent's path explosion, sps, misc_ext.

Both the parse stage and the row loop now isolate per molecule. A molecule that fails gets a row
of NaN — never a zero — and `(index, kind, message)` is reported. `featurize` isolates
unconditionally and then applies `on_error`:

| `on_error` | behavior |
| --- | --- |
| `"nan"` (default) | NaN row, warning naming the index and the molecule, output still aligned |
| `"skip"` | row dropped, warning saying alignment is lost |
| `"raise"` | `RuntimeError` naming the index, the molecule (elided if long) and the reason |

`featurize_all_from_mols(..., errors_out=[])` exposes the same isolation. Passing `None` keeps
the raising behavior, which is what the verification scripts want: there a contract violation is
the finding and should stop the run.

**Surviving rows are bit-identical** to the same molecules featurized without the failing one
present, which the test suite asserts rather than assumes.

### One uncountable pattern costs one column, not the molecule

Losing 1,269 columns because one of them is ill-defined is a heavy price, so the fragment matcher
now reports a pattern past the bound as "no count" instead of failing the molecule. That column
is NaN and everything else in the row is exact.

The dependency set is small and enumerable — only three fragment counts are read back by another
family:

| uncountable pattern | columns lost |
| --- | --- |
| `NumHDonors` | `qed`, `Lipinski` |
| `NumHAcceptors` | `Lipinski` |
| `NumRotatableBonds` | `qed`, `RotRatio`, `RotatableBond` |

On the 600-carbon reproducer, two patterns are uncountable and **four columns** are lost —
`fr_unbrch_alkane`, `RotRatio`, `nRot`, `qed` — with 1,249 of 1,270 cells still finite.
`constit.h` and `counts_ext.h` are untouched: they are handed a substituted 0 and the four
affected outputs are overwritten afterwards, so the substitution cannot leak into a column that
does not depend on it.

**A degraded row is reported as degraded, not as lost.** `featurize` warns naming the molecule,
the patterns and the reason. A NaN nobody is told about is the failure mode this codebase is
written against, and the first version of this change produced exactly that — silent NaN columns,
no warning — which is why the report is a separate `kind` rather than an afterthought.

`errors_out=None` still raises, so the verification scripts are unaffected: there an uncountable
pattern is the finding and should stop the run.

## 0.8.0 — 2026-09-02

**`qed` is emittable, appended last, and in none of the three sets.**

```python
molhume.featurize(smiles, columns=["TPSA", "qed"])                   # by name
molhume.featurize(smiles, columns=molhume.column_set("full", extra=["qed"]))   # full + qed
```

`ALL_COLUMNS` is 1,270. `column_set("full")` is still **1,269** — `full` means every descriptor,
not every possible expense. `qed` costs 69.3 us/mol, the most expensive column in the suite (116
structural-alert subgraph searches), and it is a drug-likeness *score*: a weighted geometric mean
of eight properties this matrix already carries as columns in their own right. Nobody should pay
for it without saying so. `molhume.OPTIONAL_COLUMNS` names the columns held out this way.

**It is appended, so no column index moved.** `qed` has a slot in `constit.h` that the
deduplication skipped, and naming it in place would have shifted every column above it. It is
row slot `N_ROW_COLS` and emitted column 1,269 — both last — and `column_set("full")` is still
`ALL_COLUMNS[:1269]`, which the test suite asserts.

Values match `rdkit.Chem.QED.qed` to within 1 ULP (max observed 5.6e-17 — a weighted geometric
mean of eight exp/log terms associates differently in C++ than in Python, and pretending
otherwise would make the test a tripwire for the optimizer rather than for the descriptor).
Uncomputed, it is NaN, never zero: a zero there would be a finite, plausible drug-likeness score
for a molecule nobody scored.

### The 1,269 audited

Asked whether anything is emitted that should not be, on 477,115 molecules across the 33
downstream datasets:

| check | result |
| --- | --- |
| duplicate NAMES | 0 (`DUPLICATE_COLUMNS` is empty) |
| bit-identical column pairs | 0 |
| all-NaN columns | 0 |
| constant columns | 0 |

Two pairs correlate above 0.99999 and both are genuinely two columns: `HeavyAtomCount` vs
`nHeavyAtom` differ on 1,126 rows (0.236%), and `Diameter` vs `Radius` differ on 98.1% of rows —
r = 1.000 to seven places is graph radius tracking graph diameter, not a duplicate.

Seven columns would fail the screening rule stated in the README (NaN more than half the time,
or one value for 99.9% of molecules) **on this corpus**: `MAXssNH`, `MINssNH`, `MDEN-22` for
NaN, and `TATS2`, `TATS4`, `n12FaRing`, `fr_benzodiazepine` for constancy. The rule was applied
to the deduplication corpus, not this one, and which columns sit at the margin is a property of
the corpus. Flagged, not acted on.

## 0.7.0 — 2026-09-02

**`minimal` is now the default, and `columns` decides what is COMPUTED rather than only what is
returned.** Four flags collapse into one.

```python
molhume.featurize(smiles)                         # 622 columns, the minimal set
molhume.featurize(smiles, columns="full_no_new")  # 1,109 -- what RDKit or Mordred already define
molhume.featurize(smiles, columns="full")         # all 1,269
molhume.featurize(smiles, columns=["TPSA", "AvgIpc", "BCUTc-1h"])   # exactly these, in order
```

### Breaking

- **The default output is 622 descriptors, not 1,269.** Pass `columns="full"` to get what 0.6.0
  returned.
- **`additional_descriptors=` is removed.** `columns="full_no_new"` is what `False` meant and
  `columns="full"` is what `True` meant. Passing the old keyword raises and says so.
- **`optional=` is removed from `featurize`.** What is computed now follows from `columns`.
  `featurize_all_from_mols()` still takes it.
- **`columns=None` is an error.** It used to mean "everything", which stopped being obvious the
  moment the default stopped being everything. The message names the replacement.

### `qed` was never reachable, and paying for it was a pure loss

`optional=("qed",)` computed 116 structural-alert SMARTS at 69.3 us/mol -- the most expensive
column in the suite -- and wrote the result into a row slot the deduplication had dropped. `qed`
is not in `ALL_COLUMNS`, has no name anywhere in the output row, and was returned to nobody. The
knob is gone rather than rewired; asking for `"qed"` by name now raises and explains why. `Ipc`
and `Log2Ipc` are in the same position and get the same message.

Making `qed` emittable is a schema change -- it shifts every column index above it -- so it is a
decision for a later spec, not a bug fix.

###  A silent wrong value found on the way in, in code the gate now depends on

`family_mask()` in bindings.cpp listed the families needing the hydrogen-added Gasteiger charges
as `F_AC | F_CONSTIT`. `F_SPECTRAL` was missing, so a gated run computed `BCUTc-1h` and
`BCUTc-1l` from a null charge array and produced finite, plausible, **wrong** numbers -- 650
differing cells over 400 molecules of `cpp/hard.smi`. It had never reached anyone: `families`
had exactly one caller, `cpp/bench_e2e.py`, where the only consequence was an understated
spectral timing. Deriving the mask from a column selection is what would have made it reachable.

The fix is one line. The response to it is `tests/test_families.py`, which does not review the
dependency list at all -- it compares every family, every predefined set and hand-picked manual
selections against an ungated run, cell for cell. A family left out writes ZEROS rather than
NaN, so an incomplete dependency list is exactly the failure mode that class of test exists for.

### What the gating actually saves

Measured on 1,200 molecules of `cpp/hard.smi`, one thread, best of 12 alternated repetitions,
against 918 us/mol ungated:

| selection | us/mol | |
| --- | --- | --- |
| `columns="minimal"` (622) | 762 | **17% faster** |
| `columns="full_no_new"` (1,109) | 908 | 1% -- within noise |
| `columns="full"` (1,269) | 900 | 2% -- within noise |
| `columns=["TPSA", "ExactMolWt", "SLogP"]` | 288 | **69% faster** |

The two full sets gain nothing. That is the honest result and not a disappointment: they ask for
every family, so there is nothing to skip.

Two mechanisms produce it. Whole families are skipped when no column of theirs is selected --
`minimal` skips autocorrelation, ETA and pathcount. Inside `spectral`, the most expensive family
of the nineteen at 201 us/mol of 929, individual eigensolves are skipped per column: it is four
independent sections (adjacency, eleven Burden diagonals, six Barysz matrices, the distance
matrix) and `minimal` wants only part of one of them. A spectral slot that is not computed stays
**NaN**, never zero, which is what makes per-column gating safe there where the family mask is
not.

The other eighteen families are gated only as wholes. They are either cheap, or a single fused
pass whose columns fall out of shared work -- `infocontent` costs 190 us/mol and `minimal` keeps
all 22 of its emitted columns, so there is nothing there to win.

## 0.6.0 — 2026-09-02

**`minimal-v2` now has 622 columns, up from 612 in 0.5.0.**  That is the **third** change to the
contents of a spec whose name never changed — 550 in 0.4.0, 612 in 0.5.0, 622 here. **The package
version is the only thing distinguishing them.** Editing a published spec in place stops now:
future changes get a new spec name.

**10 more `fr_*` flags restored, correcting a grouping error rather than a new finding.** 0.5.0
held out 13 flags as "duplicates of counts we already emit". Only three are: `fr_halogen` is
`[F,Cl,Br,I]` against `nF`/`nCl`/`nBr`/`nI`/`nX`, `fr_Ar_N` is the SMARTS `n`, and `fr_bicyclic`
is `[R2][R2]`. The other ten are **functional groups**, the same category as the 62 restored in
0.5.0 — `nS` counts sulfur atoms and cannot separate a sulfide from a sulfoxide from a sulfone,
and sulfones are oxidative metabolites of sulfides.

Restored: `fr_sulfone`, `fr_sulfide`, `fr_SH`, `fr_nitrile`, `fr_C_S`, `fr_alkyl_halide`,
`fr_ArN`, `fr_phos_ester`, `fr_term_acetylene`, `fr_unbrch_alkane`.

72 of the 75 `fr_*` flags are now in the spec. All 15 flags requested by the ChemPFN project are
present — `fr_sulfone` was the one missing in 0.5.0.

## 0.5.0 — 2026-09-02

**`minimal-v2` now has 612 columns, up from 550 in 0.4.0.**  The spec *name* did not change,
so **the package version is the only thing distinguishing the two sets** — if you cached
features under 0.4.0, check the installed version. Editing a published spec in place is not the
normal practice here (specs are added, not edited); it was a deliberate call taken while 0.4.0
was about an hour old with no pinned consumers.

**62 of the 75 `fr_*` substructure flags are restored.** They were dropped in 0.4.0 because they
come back from the ECFP at detection AUROC 1.000. That figure turned out to be conditional on
the **corpus**: on a 5.4%-salt corpus the same measurement gives median 0.9929, floor 0.786, and
`fr_quatN` reads 0.9995 on one corpus against 0.73 on the other. A 2×2 over radius (2 vs 3) and
decoder (logistic vs XGBoost) moves our median by under 0.001 — neither explains the gap, so
detectability was not sound grounds for the drop.

They return on **mechanism** instead: curated assertions that no structural descriptor derives —
metabolic liability (`fr_Ndealkylation1/2`, `fr_para_hydroxylation`), permanent ionization
(`fr_quatN`), toxicophores (`fr_nitro`, `fr_hdrzine`), heterocycle identity (our ring counts say
"6-membered aromatic hetero ring" but never which heteroatom), and hydroxyl type (`NumHDonors`
counts aliphatic and aromatic OH identically, though they differ by ~4 pKa units).

**13 stay out**, on the same mechanistic reasoning applied the other way: they duplicate counts
already emitted. `fr_halogen` is `[F,Cl,Br,I]` against `nF`/`nCl`/`nBr`/`nI`/`nX`; `fr_Ar_N` is
the SMARTS `n`; `fr_bicyclic` is `[R2][R2]`. Also out: `fr_ArN`, `fr_C_S`, `fr_SH`,
`fr_alkyl_halide`, `fr_nitrile`, `fr_phos_ester`, `fr_sulfide`, `fr_sulfone`,
`fr_term_acetylene`, `fr_unbrch_alkane`.

Reported by the ChemPFN project, whose fingerprint and corpus differ from ours — the kind of
conditionality a single-corpus measurement cannot reveal.

## 0.4.0 — 2026-09-02

**Breaking: `minimal-v1` is withdrawn and its API is removed.**

- `molhume.minimal_curve()`, `minimal_recovery()` and `minimal_gated()` are **gone**. They
  described a coverage curve for a specification that no longer exists, and keeping them would
  offer users a colinearity analysis we have retired.
- `minimal_columns()` now returns the frozen 550-column `minimal-v2` set and takes no `n`.
  Asking for `spec="minimal-v1"` raises an error explaining why it was withdrawn.

**Why v1 went.** It was an ordering derived by rank-revealing QR on a *linear-recoverability*
criterion: a column could be dropped if the kept ones could rebuild it linearly. That describes
a consumer that does not exist — a depth-6 boosted tree cannot split on a linear combination of
thirty columns — and when that was tested against a deeper tree and an MLP, neither recovered
the loss.

**What v2 is.** 550 columns, chosen only for being the same quantity in different units, already
present in the output, or an exact arithmetic identity. Nothing removed on a variance ranking,
which is what made v1 delete the rare tail. Full reasoning per decision in
`docs/selection/HUME_Minimal_definition.md`; family provenance in `docs/DESCRIPTOR_MAP.md`.

**What it costs**, benchmarked against the full 1,269 with the same untuned XGBoost head and the
same 5-fold scaffold folds, on 29 of the 33 grid datasets:

| panel | datasets | mean | worst |
| --- | ---: | ---: | ---: |
| ADME & tox | 10 | −1.55% | +2.79% |
| physicochemical | 6 | −0.94% | +1.49% |
| classification | 13 | −0.17% | +1.99% |
| **overall** | **29** | **−0.81%** | — |

Negative means the reduced set scored better. **No dataset moved by more than its own
fold-to-fold spread**, and a sign test puts the reduced set behind on 11 of 29 (p = 0.27) — so
this is *no measurable difference at 43% of the columns*, not evidence that fewer columns help.
For contrast, v1 cost +3.83% on the physicochemical panel with 800 columns.

 **The quantum panel is not yet included.** `qm8`, `qm9`, `qm9_gap` and `qmugs_gap` are still
running. It is the panel to watch: the 227-column autocorrelation block was dropped on a
physicochemical ablation, and autocorrelation is a distance-resolved property correlation, which
is the kind of signal an electronic-structure endpoint might depend on. If it turns out to matter
there, that will be a follow-up release rather than a change to this one.

Also in this release: six conjugation descriptors are now notation-invariant (see 0.3.0 notes
below, which were never published separately).

## 0.3.0 — 2026-09-02

**Six descriptor values change.** `linearity`, `diam_max`, `het_in_max`, `het_frac_max`,
`extra_arom_max` and `sys_max_rings` were not invariant to how a molecule is written: rewriting
the same molecule with a different atom ordering changed them, on roughly 1.2% of molecules.
That is label noise no amount of training data removes, since the same compound from a different
source file got a different number.

- The six descriptors pick a "largest" conjugated pi system. When two systems tie on size, the
  winner was decided by RDKit's atom numbering. A previous fix pinned the sort to `kind="stable"`,
  which made the value **reproducible** (same SMILES, same answer) but not **canonical** (same
  molecule, same answer) — stable sort keeps the last maximal system *in atom order*. The two
  properties were conflated.
- Ties now break on chemical invariants: size, then diameter, then heteroatom count, then
  aromatic-atom count, then the sorted multiset of atomic numbers. The first four pin all six
  outputs; the fifth makes the order total on chemically distinct systems.
- Verified with `tools/notation_stability.py`: all six now move on **zero** cells across 3,000
  molecules x 4 random rewritings, down from 126-179 cells and up to 4.2x their own SD.
- The test fixture is regenerated. Exactly those six columns moved, on 2 of 200 rows.

Also recorded, not fixed: `XATS2`, `XATS4` and `T_sum` remain notation-unstable on ~0.03% of
molecules. The cause is upstream — RDKit's SMILES round-trip is not idempotent for a Z double
bond in a medium ring when the randomized form carries the direction marker on a ring-closure
bond, so the molecule is read back as the E isomer. Reproduced with no mol-hume code involved.
Fixing it would mean overriding RDKit's stereo perception, which is not worth the 0.03%.

## 0.2.1 — 2026-09-02

- **`molhume.minimal_recovery(columns=None)`** — held-out reconstruction R² per dropped column.
  `minimal_curve()` reports a worst case over 467 columns, which cannot answer "is the
  descriptor I care about safe"; this can. Kept columns are absent rather than reported at 1.0,
  since a kept column is present, not reconstructed. At n=800: median 0.995, 44 below 0.99,
  none below 0.95.
- **`molhume.minimal_gated()`** — the 2 columns excluded from the ranking before it was derived,
  with the reason. **Neither is a dead column and neither is an error in the emitted 1,269**:
  `n5FHRing` is nonzero on 0.78% of benchmark molecules but 0.0008% of the training corpus the
  spec was derived from, so a 24k draw contained none; `MDEC-11` is 52% finite on the benchmark
  corpus (passing the emit gate) and 40% on the training corpus (failing this one). They are
  chemistry the derivation sample under-represents. With these,
  `minimal_columns() | minimal_recovery() | minimal_gated()` partitions `ALL_COLUMNS` exactly,
  and there is a test asserting it.

## 0.2.0 — 2026-09-01

Adds a reduced column specification. No change to any descriptor value, and no change to the
default behaviour of `featurize`.

- **`molhume.minimal_columns(n=800)`** — the `minimal-v1` reduced spec, an ordered ranking of
  all 1,267 eligible columns from which any prefix may be taken. Chosen so every dropped column
  is linearly recoverable from those kept, derived **label-free** by rank-revealing QR on the
  training corpus stacked with an adversarial salts-and-mixtures set. `molhume.minimal_curve()`
  publishes what each `n` costs.
- Measured downstream cost against the full 1,269, as an independent test: **free on ADME
  (+0.29% mean) and classification (−0.12%), about +3.83% mean and +7.33% worst on
  physicochemical endpoints.** Take more than 800 columns for solubility or logP work.
- `minimal-v1` is a frozen contract: `src/molhume/_minimal.py` records the sample, seed,
  `standardize` setting and library versions, and a change to it is a breaking change.

## 0.1.1 — 2026-09-01

Fixes a wrong-answer bug in `FAMILY_OFFSETS` and makes the version constraints much less
aggressive. No descriptor value changes: the fixture regenerates to the same hash.

- **`FAMILY_OFFSETS` was wrong and silently so.** It exported the offsets of the internal
  1,539-column row, while `featurize` returns 1,269 — so `ALL_COLUMNS[FAMILY_OFFSETS["ringcount"]]`
  was `ATS2Z`, a column from a different family, with nothing to indicate a problem. It is now
  `{family: (start, stop)}` half-open pairs into the emitted layout, the 19 families tile
  `[0, 1269)` exactly, and there are tests. Reported by a user slicing by family. The old values
  are still available as `RAW_FAMILY_OFFSETS` for the tools that reason about the pre-dedup row.
- **Python 3.10 is supported.** The `>=3.11` floor was never a property of the code — it came
  from this repo's pinned dev NumPy leaking into published metadata. 3.10 is the lowest
  interpreter RDKit ships across the whole supported RDKit range.
- **The RDKit cap is much looser**: `<2028.01` rather than `<2026.09`, which was the exact
  measured boundary and would have made the package uninstallable the day RDKit 2026.09 shipped.
- **An unsupported RDKit no longer breaks `import molhume`.** The pickle-format guard used to
  raise `ImportError` at import, which also took down `featurize_blocks(reader="api")` — a path
  that reads through RDKit's Python API and is unaffected by the pickle layout. The check is now
  lazy: it fires when a pickle is actually read, names your RDKit, and says what to do.
- Documented that the ~285 us/molecule figure is the **threaded** number. `threads=1` is about
  861 us/molecule on a 12-thread laptop; the table is in the README.

## 0.1.0 — 2026-09-01

First release.

- `molhume.featurize(smiles, ...)` — SMILES (or RDKit `Mol` objects) to one
  `(n_molecules, n_features)` array. 1,269 descriptors per molecule, about 285 us/molecule
  including the fingerprint.
  Column names are not returned, since they are identical for a given set of flags;
  `molhume.feature_names(**flags)` gives them in the same order.
- The default output is the 1,269 descriptors followed by 2,048 ECFP bits. The bits are
  appended *after* the descriptors, so descriptor column indices do not shift when
  `fingerprint` is turned off.
- `standardize` has no silent default: leaving it unset behaves as `"none"` and warns once,
  because what molecule the descriptors describe is the caller's decision.
- `columns`, `additional_descriptors`, `on_error`, `threads`, `fingerprint`, `fp_radius`,
  `fp_size`, `optional`, `batch_size`.
- `mol_hume` is an alias for `molhume`.
- BSD 3-Clause, matching rdkit and mordred.
- Requires `rdkit>=2024.09.1,<2026.09`. The MolPickler blob is read directly and that format is
  not a stable API, so the range is measured rather than assumed. Pickle formats 16.2.0
  (rdkit 2024.09 - 2025.09) and 16.3.0 (rdkit 2026.03) are both supported: the two differ only
  in `AtomMonomerInfo`, which a SMILES molecule never carries, and all 1,269 columns over 8,000
  molecules are bit-identical between rdkit 2025.9.2 and 2026.3.5.
- Released against RDKit 2025.9.2 as the reference; the published wheel reproduces the
  committed fixture bit-for-bit on macOS arm64, and installs and runs against RDKit 2026.3.5.
- Verified against RDKit 2025.9.2 and Mordred 1.2.0 over a 42,000-molecule corpus: 167/186
  RDKit and 412/968 Mordred columns bit-identical, 99.99% and 99.23% of values within 1e-9.
  Divergences are enumerated in `METHODS.md`.
- Wheels for CPython 3.10-3.14 on Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows.
- Values are bit-identical across RDKit releases in the supported range, but **not across
  architectures**: the exactness numbers are from macOS arm64/clang, and x86-64 moves 594
  columns (gcc) or 595 (MSVC) by at most 1.1e-14 of each column's range. NaN patterns are
  identical everywhere. See "Values are not bit-identical across architectures" in the README.

### Regenerating the test fixture

`tests/data/fixture_expected.npz` records what this build produces. When a descriptor value
changes on purpose, regenerate it with `tools/gen_fixture.py` and say here which columns moved
and why. A value that moves without an entry here is a bug.
