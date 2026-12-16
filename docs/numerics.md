# Numerical behavior

Descriptors are functions of the molecular graph and the properties perceived by RDKit.
Different RDKit releases can assign different aromaticity, ring or stereochemical properties.
Use a fixed RDKit version when reproducing training features.

The C++ code also preserves specific floating-point evaluation orders. In particular:

- Floating-point contraction is enabled within expressions, not across independent statements.
  Keep the compiler flags in `CMakeLists.txt` when modifying arithmetic.
- Small eigensolvers and LU routines are bundled so results do not depend on a system BLAS.
- Summation order and atom ordering can affect cancellation near zero. The regression test
  scales cross-platform differences by each descriptor column's range, rather than by a
  potentially near-zero individual value.
- Undefined descriptor values remain NaN. Missing values and finite zero are distinct.

Exact fixture comparisons use the reference RDKit and platform. Other RDKit versions are
checked against their live extraction API; cross-platform arithmetic differences are measured
by `tools/platform_drift.py`. Historical validation reports are on the research archive branch.
