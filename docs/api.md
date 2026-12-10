# API reference

## `featurize(smiles, **options)`

Return an `(n_molecules, n_features)` NumPy array. `smiles` is an iterable of SMILES strings
or RDKit molecules. Descriptor columns precede fingerprint bits.

| Option | Default | Meaning |
| --- | --- | --- |
| `columns` | `"default"` | Named set, frozen set name, or ordered sequence of names |
| `standardize` | `"none"`, warns when omitted | `"none"`, `"canonical"`, `"cleanup"`, or `Mol -> Mol` callable |
| `fingerprint` | `True` | Append Morgan fingerprint bits |
| `fp_radius` | `4` in development; `3` in 1.0.x | Morgan radius; diameter naming is twice this value |
| `fp_size` | `2048` | Number of fingerprint bits |
| `threads` | `0` | Descriptor workers; zero uses available hardware threads |
| `batch_size` | `4096` | Positive integer; controls intermediate memory use |
| `on_error` | `"nan"` | `"nan"`, `"raise"`, or `"skip"` |
| `dtype` | `numpy.float64` | Output array dtype |

For nested process-level parallelism, `threads=1` avoids oversubscribing descriptor workers.
Molecules with undefined individual descriptors can contain NaN values without losing the row.

## Column names and sets

- `feature_names(columns="default", fingerprint=True, fp_size=2048)` returns names in output order.
- `column_set(name, extra=())` returns descriptor names for a named set. `extra` accepts opt-in columns.
- `ALL_COLUMNS` contains every selectable descriptor, including optional columns.
- `OPTIONAL_COLUMNS` contains descriptors excluded from every preset; currently `qed`.
- `FAMILY_OFFSETS` maps families to half-open spans in `ALL_COLUMNS`.

`default-v2` and the compatibility alias `minimal-v2` contain 622 columns.
`small-v1` and `default-v1` contain 408; `minimal-v3` contains 256.
`minimal_columns()` retains its historical 622-column default; use `column_set()` for new code.

## Lower-level interfaces

`featurize_blocks(smiles, batch_size=4096, reader="pickle")` returns `(X, names)` for the
178 block descriptors. `reader="api"` obtains inputs through RDKit accessors. The matching
`featurize_blocks_from_mols()` accepts RDKit molecules directly.

`featurize_all()` and `featurize_all_from_mols()` return `(fingerprints, descriptors, names)`.
The descriptor matrix retains every column, including opt-in columns set to NaN when declined.
The `families` and `select` arguments are internal compute controls; uncomputed columns must
be discarded by callers. Prefer `featurize()` for application code.
