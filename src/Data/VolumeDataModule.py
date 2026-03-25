import pytorch_lightning as pl
from torch.utils.data import DataLoader, ConcatDataset
from typing import List, Optional
import numpy as np
from Data.Volume3DDataset import Volume3DDataset
import os
import random
import torch





class VolumeDataModule(pl.LightningDataModule):
    """
    DataModule that loads entire volumes for train/val/test from separate .h5 file lists.
    Additionally provides an 'unlabeled_dataloader' if needed for Active Learning.
    """

    def __init__(
        self,
        train_files: List[str],
        val_files: List[str],
        test_files: List[str],
        unlabeled_files: List[str],
        batch_size=1,
        num_workers=2,
        raw_key="raw",
        label_key="label",
        transform=None,
        seed: Optional[int] = None
   
    ):
        super().__init__()
        self.train_files = train_files
        self.val_files = val_files
        self.test_files = test_files
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.raw_key = raw_key
        self.label_key = label_key
        self.transform = transform
        self.seed = seed

        # Set seeds for determinism if provided
        if self.seed is not None:
            pl.seed_everything(self.seed, workers=True)
            os.environ["PL_GLOBAL_SEED"] = str(self.seed)
            random.seed(self.seed)
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)

        # We might want to keep track of "unlabeled" files for AL
        self.unlabeled_files = unlabeled_files

    def setup(self, stage: Optional[str] = None):
        # For training/validation
        if stage == "fit" or stage is None:
            self.train_dataset = Volume3DDataset(
                file_paths=self.train_files,
                raw_key=self.raw_key,
                label_key=self.label_key,
                transform=self.transform, 
                seed=self.seed  
            )
            self.val_dataset = Volume3DDataset(
                file_paths=self.val_files,
                raw_key=self.raw_key,
                label_key=self.label_key,
                transform=None,  # Usually no augmentation on val
                seed=self.seed
            )

        # For test
        if stage == "test" or stage is None:
            if len(self.test_files) > 0:
                self.test_dataset = Volume3DDataset(
                    file_paths=self.test_files,
                    raw_key=self.raw_key,
                    label_key=self.label_key,
                    transform=None, 
                    seed=self.seed
                )
            else:
                self.test_dataset = None

        # Optionally define unlabeled dataset if you want a separate set for AL
        if self.unlabeled_files:
            self.unlabeled_dataset = Volume3DDataset(
                file_paths=self.unlabeled_files,
                raw_key=self.raw_key,
                label_key=self.label_key,
                transform=None, 
                seed=self.seed
            )
        else:
            self.unlabeled_dataset = None

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,  # Usually we shuffle volumes if each volume is an item
            num_workers=self.num_workers,
            pin_memory=True
        )

    def val_dataloader(self):
        if hasattr(self, "val_dataset") and self.val_dataset is not None:
            return DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True
            )
        return None

    def test_dataloader(self):
        if hasattr(self, "test_dataset") and self.test_dataset is not None:
            return DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True
            )
        return None

    def unlabeled_dataloader(self):
        """
        Returns a loader for volumes that are currently 'unlabeled'.
        You can define this to feed active-learning queries.
        """
        if self.unlabeled_dataset is None:
            return None
        return DataLoader(
            self.unlabeled_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def labeled_dataloader(self):
        """
        Returns a loader for volumes that are currently 'unlabeled'.
        You can define this to feed active-learning queries.
        """
        if self.train_dataset is None:
            return None
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
