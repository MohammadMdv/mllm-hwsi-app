"""CLAM-style file helpers.

The upstream HWSI-MLLM repo's `wsi_core/WholeSlideImage.py` imports
`from utils.file_utils import load_pkl, save_pkl`, but the `utils/` package was not
committed upstream. These are the standard CLAM implementations (pickle + HDF5 helpers),
vendored here so the offline region-extraction stage runs.
"""
from __future__ import annotations

import pickle

import h5py
import numpy as np


def save_pkl(filename, save_object):
    with open(filename, "wb") as f:
        pickle.dump(save_object, f)


def load_pkl(filename):
    with open(filename, "rb") as f:
        return pickle.load(f)


def save_hdf5(output_path, asset_dict, attr_dict=None, mode="a"):
    """Append arrays (and optional per-dataset attrs) to an HDF5 file (CLAM convention)."""
    with h5py.File(output_path, mode) as f:
        for key, val in asset_dict.items():
            val = np.asarray(val)
            if key not in f:
                maxshape = (None,) + val.shape[1:]
                dset = f.create_dataset(
                    key, shape=val.shape, maxshape=maxshape, chunks=(1,) + val.shape[1:],
                    dtype=val.dtype,
                )
                dset[:] = val
                if attr_dict is not None and key in attr_dict:
                    for ak, av in attr_dict[key].items():
                        dset.attrs[ak] = av
            else:
                dset = f[key]
                n = val.shape[0]
                dset.resize(len(dset) + n, axis=0)
                dset[-n:] = val
    return output_path
