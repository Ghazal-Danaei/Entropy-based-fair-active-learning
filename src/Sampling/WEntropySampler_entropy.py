import torch
import numpy as np
import time
from collections import defaultdict
import pandas as pd
import os
import random

class WEntropySampler_entropy:
    def __init__(self, budget, model, device,
                 labeled_dataloader=None,
                 unlabeled_dataloader=None,
                 alpha=0.1,
                 **kwargs):
        """
        Binary-only (1-channel, sigmoid) entropy-weighted sampler.

        Group weights are derived from mean entropy per group on a chosen source
        (prefer labeled_dataloader if provided; otherwise unlabeled_dataloader).
        """
        self.budget = budget
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)

        self.labeled_dataloader = labeled_dataloader
        self.unlabeled_dataloader = unlabeled_dataloader
        self.alpha = alpha
        self.seed = kwargs.get('seed', 42)

        # Scaled entropy options
        # self.use_scaled_entropy = kwargs.get('use_scaled_entropy', False)
        # self.threshold = kwargs.get('threshold', 0.5)  # p > threshold ⇒ FG voxels

        # (Optional) clip bounds for weights
        # self.min_w = kwargs.get('min_w', 0.1)
        # self.max_w = kwargs.get('max_w', 2.0)

        self.group_weights = None
        self.group_z_scores = None
        self.biased_entropies = []
        self.nonbiased_entropies = []

        # Determinism
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    @staticmethod
    def _extract_group(file_path: str):
        """Return the group name that follows 'preprocessed' in the path."""
        parts = file_path.split('/')
        for i, part in enumerate(parts):
            if part == 'preprocessed' and i + 1 < len(parts):
                return parts[i + 1]
        return None

    def _mean_entropy_from_batch(self, probs: torch.Tensor):
        """
        Bernoulli voxel-entropy with optional scaling over FG voxels.
        Returns batch mean entropies: [B]
        """
        p = probs.clamp(1e-10, 1 - 1e-10)                    # [B,1,D,H,W]
        p = p[:, 0, ...]                                     # [B,D,H,W]
        ent = -(p * torch.log(p) + (1 - p) * torch.log1p(-p))  # [B,D,H,W]

        ent_mean = ent.mean(dim=[1, 2, 3])
        return ent_mean  # [B]

    def compute_group_weights(self, cycle: str = None, save_path: str = None):
        """
        Compute per-group weights from mean entropy on selected dataloader.

        source:
          - "labeled": use self.labeled_dataloader
          - "unlabeled": use self.unlabeled_dataloader
          - "auto": prefer labeled if available, else unlabeled
        """

        dl = self.unlabeled_dataloader
       

        self.model.eval()
        torch.manual_seed(self.seed)

        ent_list = []
        group_ent = defaultdict(list)

        with torch.no_grad():
            for batch in dl:
                inputs = batch["data"].to(self.device, non_blocking=True)
                probs, _ = self.model(inputs, return_logits=True)           # [B,1,D,H,W] (post-sigmoid)
                ent_mean = self._mean_entropy_from_batch(probs)             # [B]
                ent_list.extend(ent_mean.cpu().numpy())

                for i, fp in enumerate(batch["path"]):
                    g = self._extract_group(fp)
                    group_ent[g].append(float(ent_mean[i].cpu()))

        # Optional diagnostics
        self.biased_entropies = sorted(group_ent.get("Nondiseased-biased", []))
        self.nonbiased_entropies = sorted(group_ent.get("Nondiseased-nonbiased", []))

        ent_arr = np.asarray(ent_list, dtype=np.float32)
        mean_all = float(np.mean(ent_arr))
        std_all = float(np.std(ent_arr)) if float(np.std(ent_arr)) > 0 else 1e-10

        group_weights, group_z = {}, {}
        for g, vals in group_ent.items():
            mg = float(np.mean(vals)) if len(vals) > 0 else mean_all
            z = (mg - mean_all) / std_all
            # Increase weight for higher-than-mean entropy:
            w = 2.0 / (1.0 + np.exp(-z))          # in (0,2), strictly increasing in z
            # w = float(np.clip(w, self.min_w, self.max_w))
            group_weights[g] = w
            group_z[g] = z

        self.group_weights = group_weights
        self.group_z_scores = group_z

        if save_path:
            directory = os.path.dirname(save_path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
            rows = [{"Group": g, "Z_Score": group_z[g], "Weight": group_weights[g]} for g in group_z.keys()]
            pd.DataFrame(rows).to_csv(save_path, index=False)

        return group_weights

    def get_uncertainty(self, unlabeled_dataloader):
        """
        Compute **weighted Bernoulli entropy** for a provided unlabeled dataloader.
        Weights come from entropy on labeled (if present) else unlabeled data.
        """
        self.model.eval()
        torch.manual_seed(self.seed)

        # Pick a cycle name for logging

        if self.unlabeled_dataloader and hasattr(self.unlabeled_dataloader.dataset, "file_paths"):
            cycle_name = f"{len(self.unlabeled_dataloader.dataset.file_paths)}unlabeled"
        else:
            cycle_name = "unknown"

        z_csv_path = f"z_scores/z_scores_entropy_{cycle_name}.csv"

        # Compute weights (prefer labeled set, else unlabeled)
        self.group_weights = self.compute_group_weights(cycle=cycle_name, save_path=z_csv_path)

        uncertainty_list = []
        unlabeled_file_paths = (
            unlabeled_dataloader.dataset.file_paths
            if hasattr(unlabeled_dataloader.dataset, "file_paths") else []
        )

        start_time = time.time()
        with torch.no_grad():
            for batch in unlabeled_dataloader:
                inputs = batch["data"].to(self.device, non_blocking=True)
                probs, _ = self.model(inputs, return_logits=True)           # [B,1,D,H,W] (post-sigmoid)
                ent_mean = self._mean_entropy_from_batch(probs)             # [B]

                # Apply per-sample group weight
                for i, fp in enumerate(batch["path"]):
                    g = self._extract_group(fp)
                    w = self.group_weights.get(g, 1.0) if self.group_weights else 1.0
                    uncertainty_list.append(float(ent_mean[i].cpu()) * float(w))

        sampling_time = time.time() - start_time
        return unlabeled_file_paths, uncertainty_list, sampling_time
