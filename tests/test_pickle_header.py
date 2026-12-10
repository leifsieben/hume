"""Version metadata must not reject an otherwise unchanged molecule."""
import struct

import numpy as np
import pytest
from rdkit import Chem

from molhume import _core
from molhume._extract import extract_pickles


@pytest.mark.parametrize('version', [(16, 4, 0), (99, 99, 99)])
def test_version_metadata_does_not_change_extraction(version):
    p = extract_pickles([Chem.MolFromSmiles('CC(=O)Oc1ccccc1C(=O)O')])
    blob = p.blobs[0]
    changed = blob[:8] + struct.pack('<3i', *version) + blob[20:]
    expected = _core.pickle_extract([blob])
    actual = _core.pickle_extract([changed])
    for a, b in zip(expected, actual):
        np.testing.assert_array_equal(a, b)


def test_truncated_header_is_still_rejected():
    with pytest.raises(RuntimeError):
        _core.pickle_check(b'\xef\xbe\xad\xde')


def test_reader_matches_live_rdkit_api(smiles):
    from molhume._extract import extract

    mols = [Chem.MolFromSmiles(s) for s in smiles]
    pickles = extract_pickles(mols, stereo=False)
    actual = _core.pickle_extract(pickles.blobs)
    batch = extract(mols, stereo=False)
    fields = ('atom_off', 'bond_off', 'chg_ok', 'atom_i', 'atom_d',
              'bond_i', 'bond_s', 'bond_d')
    for key, values in zip(fields, actual):
        np.testing.assert_array_equal(values, getattr(batch, key), err_msg=key)
    api_blocks = _core.blocks(*(getattr(batch, key) for key in fields))
    np.testing.assert_array_equal(_core.blocks_from_pickles(pickles.blobs), api_blocks)
