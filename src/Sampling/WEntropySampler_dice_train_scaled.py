import torch
import numpy as np
import time
from collections import defaultdict
from typing import Optional
import pandas as pd
import os
import random
import skimage.morphology as morpho

class WEntropySampler_dice_train2:
    def __init__(self, budget, model, device,
                 labeled_dataloader=None,
                 test_dataloader=None,
                 alpha=0.01,
                 **kwargs):
        """
        Binary-only (1-channel, sigmoid) *train*-time weighted entropy sampler.
        We compute group weights from the *labeled_dataloader* (train set).
        """
        self.budget = budget
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)

        self.test_dataloader = test_dataloader
        self.labeled_dataloader = labeled_dataloader
        self.alpha = alpha
        self.seed = kwargs.get('seed', 42)

        # Scaled entropy knobs (default True here)
        self.use_scaled_entropy = kwargs.get('use_scaled_entropy', True)
        self.threshold = kwargs.get('threshold', 0.5)  # p > threshold ⇒ FG
        self.num_dilations = kwargs.get('num_dilations', 1)  # radius for dilation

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

    @staticmethod
    def _labels_to_binary(labels: torch.Tensor) -> torch.Tensor:
        """
        Ensure labels are [B,D,H,W] float in {0,1}.
        Accepts [B,1,D,H,W] or [B,D,H,W] or (rare) one-hot -> uses channel 1 as FG.
        """
        if labels.ndim == 5:
            if labels.shape[1] == 1:
                labels = labels[:, 0, ...]
            else:
                labels = labels[:, 1, ...]  # treat channel 1 as FG if one-hot
        return labels.float()

    @staticmethod
    def _dice_from_fg_prob(fg_prob: torch.Tensor, labels_bin: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
        """
        Dice for foreground vs background using a threshold on fg_prob.
        fg_prob: [B,D,H,W], labels_bin: [B,D,H,W]
        """
        preds_bin = (fg_prob > thr).float()
        inter = (preds_bin * labels_bin).sum(dim=[1, 2, 3])
        denom = preds_bin.sum(dim=[1, 2, 3]) + labels_bin.sum(dim=[1, 2, 3])
        dice = (2.0 * inter + 1e-6) / (denom + 1e-6)
        return dice  # [B]

    # ---------- dilation helper (3D ball) ----------
    @staticmethod
    def operator_dilation_ball_radius(
        input_mask: np.ndarray,
        operator_parameter: int,
        se_params_: Optional[dict] = None,
    ) -> np.ndarray:
        """
        3D dilation of a binary mask with a ball structuring element.
        """
        if input_mask.ndim != 3:
            raise ValueError(f"input_mask must be 3D, got shape {input_mask.shape}")

        radius = int(operator_parameter)

        if se_params_ is None:
            se_params_ = {}
        se_params_clean = {k: v for k, v in se_params_.items() if k != "strict_radius"}

        b_se = morpho.ball(radius, **se_params_clean)

        input_bool = input_mask.astype(bool)
        dilated = morpho.binary_dilation(input_bool, b_se)

        return dilated.astype(bool)

    def compute_group_weights(self, cycle=None, save_path=None):
        """
        Compute per-group weights using Dice on the **labeled_dataloader** (train set).
        """
        if self.labeled_dataloader is None:
            raise ValueError("labeled_dataloader is required to compute Dice-based group weights.")

        self.model.eval()
        torch.manual_seed(self.seed)

        dice_list = []
        group_dices = defaultdict(list)

        with torch.no_grad():
            for batch in self.labeled_dataloader:
                inputs = batch["data"].to(self.device, non_blocking=True)
                labels = batch["label"].to(self.device, non_blocking=True)

                probs, _ = self.model(inputs, return_logits=True)           # [B,1,D,H,W] post-sigmoid
                p = probs.clamp(1e-10, 1 - 1e-10)
                fg_prob = p[:, 0, ...]                                     # [B,D,H,W]
                labels_bin = self._labels_to_binary(labels)                # [B,D,H,W]

                dice_b = self._dice_from_fg_prob(fg_prob, labels_bin, thr=0.5)  # [B]
                dice_list.extend(dice_b.cpu().numpy())

                for i, file_path in enumerate(batch["path"]):
                    group = self._extract_group(file_path)
                    group_dices[group].append(float(dice_b[i].cpu()))

        dice_array = np.asarray(dice_list, dtype=np.float32)
        mean_all = float(np.mean(dice_array))
        std_all = float(np.std(dice_array)) if float(np.std(dice_array)) > 0 else 1e-10

        group_weights, group_z = {}, {}
        for group, dices in group_dices.items():
            mean_group = float(np.mean(dices)) if len(dices) > 0 else mean_all
            z = (mean_all - mean_group ) / std_all
            group_z[group] = z
# Here, z > 0 means worse-than-mean performance, z < 0 means better-than-mean.
            # w = 2.0 / (1.0 + np.exp(-z))           # in (0,2], ~1 when z≈0
            
            

        
        unnorm = {g: np.exp(z) for g, z in group_z.items()}
        denom = sum(unnorm.values())
        group_weights = {g: unnorm[g] / denom for g in group_z.keys()}

        self.group_weights = group_weights
        self.group_z_scores = group_z

        # Optional CSV
        if save_path:
            directory = os.path.dirname(save_path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
            rows = [{"Group": g, "Z_Score": group_z[g], "Weight": group_weights[g]} for g in group_z.keys()]
            pd.DataFrame(rows).to_csv(save_path, index=False)

        return group_weights

    def get_uncertainty(self, unlabeled_dataloader):
        """
        Compute weighted (optionally scaled) **Bernoulli entropy** for unlabeled data.
        - If use_scaled_entropy=True: average entropy only over voxels within a dilated
          prediction mask (p > threshold then dilated by `num_dilations`).
        - Else: whole-volume mean entropy.
        """
        self.model.eval()
        torch.manual_seed(self.seed)

        cycle_name = (
            f"{len(self.labeled_dataloader.dataset.file_paths)}labeled"
            if self.labeled_dataloader and hasattr(self.labeled_dataloader.dataset, "file_paths")
            else "unknown"
        )
        z_csv_path = f"z_scores/z_scores_{cycle_name}.csv"

        # Weights from the train (labeled) set
        self.group_weights = self.compute_group_weights(cycle=cycle_name, save_path=z_csv_path)

        uncertainty_list = []
        unlabeled_file_paths = (
            unlabeled_dataloader.dataset.file_paths
            if hasattr(unlabeled_dataloader.dataset, "file_paths") else []
        )
        group_entropies = defaultdict(list)

        start_time = time.time()

        with torch.no_grad():
            for batch in unlabeled_dataloader:
                inputs = batch["data"].to(self.device, non_blocking=True)
                probs, _ = self.model(inputs, return_logits=True)           # [B,1,D,H,W]
                p = probs.clamp(1e-10, 1 - 1e-10)[:, 0, ...]                # [B,D,H,W]

                # Bernoulli voxel entropy
                ent = -(p * torch.log(p) + (1 - p) * torch.log1p(-p))       # [B,D,H,W]

                if self.use_scaled_entropy:
                    fg_mask = (p > self.threshold)                          # [B,D,H,W] bool tensor
                    B = fg_mask.shape[0]
                    dilated_masks = []

                    for b in range(B):
                        mask_np = fg_mask[b].cpu().numpy().astype(bool)
                        if self.num_dilations and self.num_dilations > 0:
                            dilated_np = self.operator_dilation_ball_radius(
                                mask_np,
                                operator_parameter=self.num_dilations,
                                se_params_={"strict_radius": False},
                            )
                        else:
                            dilated_np = mask_np
                        dilated_t = torch.from_numpy(dilated_np).to(self.device)
                        dilated_masks.append(dilated_t)

                    region_mask = torch.stack(dilated_masks, dim=0).float()  # [B,D,H,W]
                    vol = region_mask.sum(dim=[1, 2, 3]).clamp(min=1.0)      # avoid /0
                    ent_mean = (ent * region_mask).sum(dim=[1, 2, 3]) / vol  # [B]
                else:
                    ent_mean = ent.mean(dim=[1, 2, 3])                      # [B]

                # Apply per-sample group weight
                for i, file_path in enumerate(batch["path"]):
                    group = self._extract_group(file_path)
                    group_entropies[group].append(float(ent_mean[i].cpu()))
                    w = self.group_weights.get(group, 1.0) if self.group_weights else 1.0
                    weighted_entropy = float(ent_mean[i].cpu()) * float(w)
                    uncertainty_list.append(weighted_entropy)

        self.biased_entropies = sorted(group_entropies.get("Nondiseased-biased", []))
        self.nonbiased_entropies = sorted(group_entropies.get("Nondiseased-nonbiased", []))

        sampling_time = time.time() - start_time
        return unlabeled_file_paths, uncertainty_list, sampling_time
