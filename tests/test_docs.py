"""Examples and counts documented for the public interface."""
import numpy as np
import molhume


def test_readme_example():
    options = dict(columns="default-v2", standardize="none")
    X = molhume.featurize(["CCO", "CC(=O)Oc1ccccc1C(=O)O"], **options)
    assert X.shape == (2, 2670)
    assert len(molhume.feature_names(columns="default-v2")) == X.shape[1]
    assert np.isfinite(X).any()


def test_documented_column_counts():
    for name, count in {"default-v2": 622, "small-v1": 408, "minimal-v3": 256,
                        "full_no_new": 1109, "full": 1269}.items():
        assert len(molhume.column_set(name)) == count
