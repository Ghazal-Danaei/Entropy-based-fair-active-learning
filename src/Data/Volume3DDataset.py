import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import os
import random
from pathlib import Path
import h5py
from pytorch_lightning import seed_everything

class Volume3DDataset(Dataset):
    """
    Loads whole 3D volumes from HDF5 files, one volume per file path.
    Expects each .h5 file to have 'raw' (and optionally 'label') datasets.
    """

    def __init__(
        self,
        file_paths,
        raw_key="raw",
        label_key="label",
        transform=None,
        seed = None
    ):
        """
        Args:
            file_paths (list[str]): List of .h5 file paths. Each file is one volume.
            raw_key (str): The HDF5 group/key under which the raw data is stored.
            label_key (str): The HDF5 group/key under which the label data is stored.
            transform (callable): Optional transform that takes a dict{"data":..., "label":...}
        """
        super().__init__()
        # self.file_paths = sorted(file_paths)
        self.file_paths = file_paths
        # print(f"Sorted file_paths: {self.file_paths}")
        self.raw_key = raw_key
        self.label_key = label_key
        self.transform = transform

        if seed is not None:
            seed_everything(seed, workers=True)
            os.environ["PL_GLOBAL_SEED"] = str(seed)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        h5_path = self.file_paths[idx]
        file_stem = Path(h5_path).stem

        with h5py.File(h5_path, 'r') as hf:
            raw = hf[self.raw_key][:]
            label = hf[self.label_key][:] if self.label_key in hf else None

       # Ensure shape is (C, D, H, W)
        if raw.ndim == 3:
            raw = raw[None]
        if label is not None and label.ndim == 3:
            label = label[None]


        raw_t = torch.from_numpy(raw).float()
        if label is not None:
            label_t = torch.from_numpy(label).float()
        else:
            label_t = torch.zeros_like(raw_t)

        sample = {
            "data": raw_t,     # (C, D, H, W)
            "label": label_t,  # (C, D, H, W)
            "file_stem": file_stem,
            "path" : h5_path
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
