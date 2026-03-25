import torch
import numpy as np
from collections import defaultdict
import time
import random
import skimage.morphology as morpho
from typing import Optional
class EntropySampler2:
    def __init__(self, budget, model, device, labeled_dataloader=None, test_dataloader=None, **kwargs):
        """
        Initialize the EntropySampler.

        Args:
            budget (int): Number of samples to select.
            model (Lightning3DUNet): The model to use for uncertainty computation.
            device (str or torch.device): Device to run the model on.
            **kwargs: Additional arguments like 'seed'.
        """
        self.budget = budget
        self.model = model
        self.device = torch.device(device)  
        self.model.to(self.device)
        self.test_dataloader = test_dataloader
        self.labeled_dataloader = labeled_dataloader
        self.seed = kwargs.get('seed', 42)
        self.group_weights = None
        self.group_z_scores = None  # <── NEW attribute
        self.biased_entropies=[]
        self.nonbiased_entropies=[]
        self.alpha=0.01
        self.use_scaled_entropy = kwargs.get('use_scaled_entropy', True)
        self.threshold = kwargs.get('threshold', 0.5)
        self.num_dilations = kwargs.get('num_dilations', 1)  # radius for dilation


        # Set seeds for determinism
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
 
        
    @staticmethod
    def _extract_group(file_path):
        """
        Extracts the demographic group (e.g., 'BF', 'BM', 'WM', 'WF') from a file path.

        Args:
            file_path (str): Path to an .h5 file, e.g., '.../BF/Train/289555.h5'.

        Returns:
            str: The group identifier (e.g., 'BF'), or None if not found.
        """
        parts = file_path.split('/')
        for i, part in enumerate(parts):
            if part == 'preprocessed':
                return parts[i+1]
        return None

    # ---------- dilation helper (3D ball) ----------
    @staticmethod
    def operator_dilation_ball_radius(
        input_mask: np.ndarray,
        operator_parameter: int,
        se_params_: Optional[dict] = None,
    ) -> np.ndarray:
        """
        3D dilation of a binary mask with a ball structuring element.
        input_mask: 3D numpy array (D,H,W) of bool or 0/1.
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

    def _extract_probs_and_masks(self, probs_in, labels=None, fg_idx=1, thr=0.5):
        """
        Returns:
        probs:  [B,1,D,H,W] if binary, else [B,C,D,H,W]
        fg_prob: [B,D,H,W]  (foreground prob)
        fg_mask: [B,D,H,W]  (1 if fg_prob > thr)
        head_type: "binary" or "multiclass"
        """
        C = probs_in.shape[1]
        if C == 1:
            # Binary Bernoulli head
            p = probs_in.clamp(1e-10, 1-1e-10)  # [B,1,D,H,W] already sigmoid
            fg_prob = p[:, 0, ...]                           # [B,D,H,W]
            fg_mask = (fg_prob > thr).float()
            return p, fg_prob, fg_mask, "binary"
        else:
            # Multiclass head
            probs = probs_in.clamp(1e-10, 1.0)  # [B,C,D,H,W] already softmax
            fg_prob = probs[:, fg_idx, ...]                         # assume class 1 is foreground
            fg_mask = (fg_prob > thr).float()
            return probs, fg_prob, fg_mask, "multiclass"

    def _dice_from_probs(self, fg_prob, labels, thr=0.5):
        """
        Dice for foreground vs background using a binary mask threshold on fg_prob.
        Assumes labels are either [B,1,D,H,W] (binary) or [B,D,H,W].
        """
        preds_bin = (fg_prob > thr).float()  # [B,D,H,W]
        # make labels binary [B,D,H,W]
        if labels.ndim == 5:
            if labels.shape[1] == 1:
                labels_bin = labels[:, 0, ...].float()
            else:
                # if labels provided as one-hot with C channels, assume channel 1 is FG
                labels_bin = labels[:, 1, ...].float()
        else:
            labels_bin = labels.float()

        inter = (preds_bin * labels_bin).sum(dim=[1,2,3])
        denom = preds_bin.sum(dim=[1,2,3]) + labels_bin.sum(dim=[1,2,3])
        dice = (2*inter + 1e-6) / (denom + 1e-6)  # [B]
        return dice
    
    def compute_group_weights(self):
        if self.test_dataloader is None:
            raise ValueError("test_dataloader is required to compute Dice-based group weights")

        self.model.eval()
        dice_list = []
        group_dices = defaultdict(list)

        with torch.no_grad():
            for batch in self.test_dataloader:
                inputs = batch["data"].to(self.device, non_blocking=True)
                labels = batch["label"].to(self.device, non_blocking=True)
                probs, logits = self.model(inputs, return_logits=True)

                # probs + foreground prob/mask (probs already sigmoid/softmax)
                probs, fg_prob, _, _ = self._extract_probs_and_masks(
                    probs, labels=labels, fg_idx=1, thr=0.5
                )
                dice_mean = self._dice_from_probs(fg_prob, labels, thr=0.5)  # [B]

                dice_list.extend(dice_mean.cpu().numpy())

                for i, file_path in enumerate(batch["path"]):
                    group = self._extract_group(file_path)
                    group_dices[group].append(float(dice_mean[i].cpu()))

        dice_array = np.array(dice_list)
        mean_all = float(np.mean(dice_array))
        std_all = float(np.std(dice_array)) if np.std(dice_array) > 0 else 1e-10

        group_weights, group_z = {}, {}
        for group, dices in group_dices.items():
            mean_group = float(np.mean(dices))
            z_score = (mean_group - mean_all) / std_all
            weight = 1 - self.alpha * z_score
            group_weights[group] = max(weight, 0.0)
            group_z[group] = z_score

        self.group_weights = group_weights
        self.group_z_scores = group_z
        return group_weights




    def get_uncertainty(self, unlabeled_dataloader):
        """
        Entropy-based uncertainty. If self.use_scaled_entropy:
        - average entropy only over voxels in a (optionally dilated) foreground mask
        - otherwise average over the whole volume
        Supports both binary (sigmoid) and multiclass (softmax) heads.
        """
        self.model.eval()
        # Entropy2 does not use group weighting; keep empty dicts for downstream logging
        self.group_weights = {}
        self.group_z_scores = {}

        uncertainty_list = []
        unlabeled_file_paths = unlabeled_dataloader.dataset.file_paths
        start_time = time.time()
        group_entropies = defaultdict(list)

        with torch.no_grad():
            for batch in unlabeled_dataloader:
                inputs = batch["data"].to(self.device, non_blocking=True)
                probs, logits = self.model(inputs, return_logits=True)

                probs, fg_prob, fg_mask, head_type = self._extract_probs_and_masks(
                    probs, labels=None, fg_idx=1, thr=self.threshold
                )

                if head_type == "binary":
                    # Bernoulli entropy: H(p) = -p log p - (1-p) log (1-p)
                    p = probs[:, 0, ...]  # [B,D,H,W]
                    ent = -(p*torch.log(p) + (1-p)*torch.log1p(-p))  # [B,D,H,W]
                else:
                    # Categorical entropy: H(P) = -sum_c P_c log P_c
                    ent = -(probs * torch.log(probs)).sum(dim=1)      # [B,D,H,W]

                if self.use_scaled_entropy:
                    # Threshold predictions to build a hard mask, then optionally dilate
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

                    region_mask = torch.stack(dilated_masks, dim=0).float()   # [B,D,H,W]
                    vol = region_mask.sum(dim=[1,2,3]).clamp(min=1.0)        # avoid /0
                    ent_mean = (ent * region_mask).sum(dim=[1,2,3]) / vol
                else:
                    ent_mean = ent.mean(dim=[1,2,3])

                for i, file_path in enumerate(batch["path"]):
                    group = self._extract_group(file_path)
                    group_entropies[group].append(float(ent_mean[i].cpu()))
                uncertainty_list.extend(ent_mean.cpu().numpy())

        sampling_time = time.time() - start_time
        self.biased_entropies = sorted(group_entropies.get("Nondiseased-biased", []))
        self.nonbiased_entropies = sorted(group_entropies.get("Nondiseased-nonbiased", []))
        return unlabeled_file_paths, uncertainty_list, sampling_time
