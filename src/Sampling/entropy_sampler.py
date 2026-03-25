import torch
import numpy as np
from collections import defaultdict
import time
import random
class EntropySampler:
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
    
    def compute_group_weights(self):
        if self.test_dataloader is None:
            raise ValueError("test_dataloader is required to compute Dice-based group weights")

        # Set model to evaluation mode
        self.model.eval()


        # Lists to store Dice scores
        dice_list = []
        group_dices = defaultdict(list)

        with torch.no_grad():
            for batch in self.test_dataloader:
                inputs = batch["data"].to(self.device, non_blocking=True)
                labels = batch["label"].to(self.device, non_blocking=True)
                # Get model predictions
                probs, logits = self.model(inputs, return_logits=True)

                # Compute Dice scores based on number of output channels
                num_classes = 1
                if num_classes == 1:  # Binary segmentation
                    preds_bin = (probs > 0.5).float()                      # [B,1,D,H,W]
                    labels_bin = labels.float()                            # expect [B,1,D,H,W]
                    # Dice over foreground
                    inter = (preds_bin * labels_bin).sum(dim=[2,3,4])
                    denom = preds_bin.sum(dim=[2,3,4]) + labels_bin.sum(dim=[2,3,4])
                    dice_mean = (2*inter + 1e-6) / (denom + 1e-6)          # [B]
                else:  # Multi-class segmentation
                    preds = torch.argmax(logits, dim=1)  # [B, D, H, W]
                    labels = labels.long()
                    dice_per_class = []
                    # print(f"Preds shape: {preds.shape}, Labels shape: {labels.shape}, Logits shape: {logits.shape}")
                    for c in range(num_classes):
                        # Binary mask for predictions: 1 where class is c, 0 otherwise
                        pred_c = (preds == c).float()  # Shape: [4, 128, 200, 200]
                        
                        # Extract the one-hot channel for class c from labels
                        label_c = labels[:, c, :, :, :].float()  # Shape: [4, 128, 200, 200]
                        
                        # Compute intersection and sums
                        intersection = (pred_c * label_c).sum(dim=[1, 2, 3])  # Sum over spatial dims: [4]
                        sum_pred = pred_c.sum(dim=[1, 2, 3])                  # [4]
                        sum_label = label_c.sum(dim=[1, 2, 3])                # [4]
                        
                        # Dice score per class with a small epsilon to avoid division by zero
                        dice_c = (2. * intersection + 1e-6) / (sum_pred + sum_label + 1e-6)  # [4]
                        dice_per_class.append(dice_c)

                    # Stack Dice scores for each class and average over classes
                    dice_mean = torch.stack(dice_per_class, dim=1).mean(dim=1)  # [4]

                # Store Dice scores
                dice_list.extend(dice_mean.cpu().numpy())

                # Assign Dice scores to groups
                for i, file_path in enumerate(batch["path"]):
                    group = self._extract_group(file_path)  
                    group_dices[group].append(dice_mean[i].cpu().numpy())

        # Compute overall mean and standard deviation of Dice scores
        dice_array = np.array(dice_list)
        mean_all = np.mean(dice_array)
        std_all = np.std(dice_array) if np.std(dice_array) > 0 else 1e-10

        # Compute group weights
        group_weights, group_z = {} , {}
        for group, dices in group_dices.items():
            mean_group = np.mean(dices)
            z_score = (mean_group - mean_all) / std_all
            weight = 1 - self.alpha * z_score
            group_weights[group] = max(weight, 0.0)  # Ensure non-negative weight
            group_z[group]       = z_score 


        self.group_weights  = group_weights
        self.group_z_scores = group_z          # <── NEW attribute
        return group_weights




    def get_uncertainty(self, unlabeled_dataloader):
        """
        Compute entropy-based uncertainty for samples in the unlabeled dataloader.

        Args:
            unlabeled_dataloader (DataLoader): DataLoader with unlabeled data.

        Returns:
            tuple: (unlabeled_file_paths, uncertainty_list, sampling_time)
        """
        self.model.eval()
        self.group_weights = self.compute_group_weights()

        uncertainty_list = []
        unlabeled_file_paths = unlabeled_dataloader.dataset.file_paths

        start_time = time.time()

        group_entropies = defaultdict(list)
        

        with torch.no_grad():
            for batch in unlabeled_dataloader:
                inputs = batch["data"].to(self.device, non_blocking=True)
                probs, logits = self.model(inputs, return_logits=True)  # probs already sigmoid
                p = probs.clamp(1e-6, 1 - 1e-6)                        # [B,1,D,H,W]
                
                ent = -(p * torch.log(p) + (1 - p) * torch.log(1 - p) ) # [B, 1, D, H, W]
                ent = ent[:, 0]

                entropy_mean = ent.mean(dim=[1, 2, 3]) # [B]
                uncertainty_list.extend(entropy_mean.cpu().numpy())

                for i, file_path in enumerate(batch["path"]):
                    group = self._extract_group(file_path)
                    group_entropies[group].append(entropy_mean[i].cpu().numpy())



        sampling_time = time.time() - start_time
        self.biased_entropies =  group_entropies["Nondiseased-biased"]
        self.nonbiased_entropies = group_entropies["Nondiseased-nonbiased"]
        return unlabeled_file_paths, uncertainty_list, sampling_time