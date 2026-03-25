import numpy as np
import skimage.morphology as morpho
from typing import Optional
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def operator_dilation_ball_radius(
    input_mask: np.ndarray,
    operator_parameter: int,
    se_params_: Optional[dict] = None,
) -> np.ndarray:
    """
    3D version of operator_dilation_disk_radius.

    Parameters
    ----------
    input_mask : np.ndarray
        3D binary mask (Z, Y, X) or (X, Y, Z) – any 3D shape is fine.
    operator_parameter : int
        Radius of the structuring element (number of dilations / margin size).
    se_params_ : dict, optional
        Extra keyword args for skimage.morphology.ball (currently not really
        needed; kept for API similarity).

    Returns
    -------
    np.ndarray
        Dilated 3D binary mask with the same shape as input_mask.
    """
    if input_mask.ndim != 3:
        raise ValueError(f"input_mask must be 3D, got shape {input_mask.shape}")

    radius = int(operator_parameter)

    # Structuring element: 3D ball
    # We ignore 'strict_radius' here because skimage.morphology.ball
    # doesn't support it; it's mainly for 2D disk.
    if se_params_ is None:
        se_params_ = {}
    se_params_clean = {k: v for k, v in se_params_.items() if k != "strict_radius"}

    b_se = morpho.ball(radius, **se_params_clean)

    # Ensure mask is boolean
    input_bool = input_mask.astype(bool)
    dilated = morpho.binary_dilation(input_bool, b_se)

    return dilated.astype(input_mask.dtype)


if __name__ == "__main__":
    # ---- 1. Load segmentation ----
    seg_file_path = (
        "/home/at84490/Documents/projects/Active-learning-project/"
        "StochasticBatchAL-main2-scheduler/data/Caudate/preprocessed/"
        "train/label_reconstructed_from_affine/1.nii.gz"
    )
    seg_img = nib.load(seg_file_path)
    seg_data = seg_img.get_fdata()  # float array

    # Make it a binary mask (foreground = seg > 0)
    pred_mask_3d = seg_data > 0

    # ---- 2. Apply 3D dilation ----
    num_dilations = 1  # you can change this
    dilated_mask_3d = operator_dilation_ball_radius(
        input_mask=pred_mask_3d,
        operator_parameter=num_dilations,
        se_params_={"strict_radius": False},  # ignored for ball, but harmless
    )

    # ---- 3. Pick a random non-empty slice along the first axis (Z) ----
    # valid_slices = indices where there is at least one foreground voxel
    valid_slices = np.where(pred_mask_3d.any(axis=(1, 2)))[0]
    if len(valid_slices) > 0:
        z = np.random.choice(valid_slices)
    else:
        # fallback: middle slice
        z = pred_mask_3d.shape[0] // 2

    original_slice = pred_mask_3d[z]
    dilated_slice = dilated_mask_3d[z]

    # Margin = dilated minus original
    margin_slice = dilated_slice & (~original_slice)

    # ---- 4. Build a combined label map for plotting ----
    # 0 = background, 1 = original mask, 2 = margin
    combined = np.zeros_like(original_slice, dtype=np.uint8)
    combined[original_slice] = 1
    combined[margin_slice] = 2

    # Define colors: background = black, original = green, margin = red
    cmap = ListedColormap(["black", "lime", "red"])
    

    # ---- 5. Plot ----
    plt.figure(figsize=(6, 6))
    plt.imshow(combined, cmap=cmap, interpolation="nearest")
    plt.title(f"Random slice z={z}\nGreen=original mask, Red=dilation margin")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
