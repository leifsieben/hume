# mol-hume

Molecular descriptors and Morgan fingerprints for machine learning, from SMILES or RDKit molecules.

## Install

```bash
pip install mol-hume
```

Requires Python 3.10 or later. Wheels are available for Linux, macOS and Windows. On Intel Macs, use Python 3.14 or earlier and `rdkit<=2025.9.2`.

## Quick start

```python
import molhume

smiles = ["CCO", "CC(=O)Oc1ccccc1C(=O)O"]
X = molhume.featurize(smiles, columns="default-v2", standardize="none")
names = molhume.feature_names(columns="default-v2")
```

`X` is a NumPy array with one row per molecule. By default it contains 622 descriptors and 2,048 fingerprint bits. Use `fingerprint=False` to return descriptors alone.

## Choose descriptors

Set `columns` to `"default"` (622 descriptors), `"small"` (408), `"minimal"` (256), `"full_no_new"` (1,109), or `"full"` (1,269). You can also provide a list of descriptor names:

```python
X = molhume.featurize(
    smiles,
    columns=["TPSA", "ExactMolWt", "SLogP"],
    fingerprint=False,
    standardize="none",
)
```

Pass the same column and fingerprint options to `feature_names()`. For reproducible model inputs, use a versioned set name such as `default-v2` and pin your RDKit version.

## Molecule preparation and errors

Choose `standardize="none"` to use the supplied molecule, `"canonical"` for a SMILES round-trip, or `"cleanup"` to normalize, select the largest fragment and uncharge it. You can also pass a function that accepts and returns an RDKit molecule.

By default, failed molecules produce rows of NaN. Set `on_error="raise"` to stop on an error or `on_error="skip"` to drop failed rows. Some descriptors may be undefined for otherwise valid molecules.

See the [repository](https://github.com/leifsieben/hume) for the API reference and further documentation.

## License

BSD 3-Clause. Descriptor definitions and parameter tables draw in part on [RDKit](https://www.rdkit.org/) and [Mordred](https://github.com/mordred-descriptor/mordred).
