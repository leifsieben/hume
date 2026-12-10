# mol-hume

Molecular descriptors and Morgan fingerprints, computed in C++ from RDKit molecules.

## Installation

```bash
python -m pip install mol-hume
```

Python 3.10 or later is required. Wheels are published for Linux, macOS and Windows.
Intel macOS supports Python up to 3.14 and requires `rdkit<=2025.9.2`.

## Quick start

```python
import molhume

smiles = ["CCO", "CC(=O)Oc1ccccc1C(=O)O"]
X = molhume.featurize(smiles, columns="default-v2", standardize="none")
print(X.shape)  # (2, 2670): 622 descriptors followed by 2,048 fingerprint bits

names = molhume.feature_names(columns="default-v2")
```

`featurize` returns a NumPy array with one row per molecule. It accepts SMILES strings
or RDKit `Mol` objects. These are computed molecular features; no trained model or
checkpoint download is required.

## Column sets

| Set | Descriptors | Frozen name |
| --- | ---: | --- |
| `default` | 622 | `default-v2` |
| `small` | 408 | `small-v1` |
| `minimal` | 256 | `minimal-v3` |
| `full_no_new` | 1,109 | — |
| `full` | 1,269 | — |

Fingerprint bits are appended to each set by default. Use `fingerprint=False` for
descriptors alone, or select individual descriptors in the required order:

```python
X = molhume.featurize(
    ["CCO"],
    columns=["TPSA", "ExactMolWt", "SLogP"],
    fingerprint=False,
    standardize="none",
)
```

Use the same column and fingerprint options with `feature_names()`. Versioned names
preserve the schema of saved models. `qed` is opt-in and can be requested by name or
with `column_set("full", extra=["qed"])`.

## Molecule preparation and errors

Choose `standardize="none"` to use the supplied molecule, `"canonical"` for a SMILES
round-trip, or `"cleanup"` to normalize, select the largest fragment and uncharge.
A callable accepting and returning an RDKit molecule is also supported.

`on_error="nan"` preserves failed rows as NaN. Use `"raise"` to stop on an error or
`"skip"` to discard failed rows. Some individual descriptors can be undefined for
otherwise valid molecules.

RDKit versions can change perceived molecular properties and therefore descriptor values.
Pin RDKit when reproducing a saved model. The molecule reader does not reject inputs based
on MolPickler version metadata.

See [API reference](docs/api.md), [development](docs/development.md), and
[numerical behavior](docs/numerics.md).

## Research archive

Paper figures, benchmark results, verification experiments and cluster-job tooling are
preserved on [`archive/research-2026-12-10`](https://github.com/leifsieben/hume/tree/archive/research-2026-12-10).
The main branch contains the maintained library and its tests.

## License and acknowledgments

BSD 3-Clause; see [LICENSE](LICENSE). Descriptor definitions and parameter tables derive
in part from [RDKit](https://www.rdkit.org/) and
[Mordred](https://github.com/mordred-descriptor/mordred), both BSD 3-Clause projects.
See [third-party notices](THIRD_PARTY_NOTICES.md).
