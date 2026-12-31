import numpy as np
from numpy.typing import NDArray
import cv2
from skimage.metrics import structural_similarity as ssim

from .dcp import get_dark_channel
from .atm_light import get_A
from .transmission import get_t
from .refine_tmap import refine_tmap
from .reconstruction import reconstruct
from .utils.utility import scene_depth


# -------------------------------
# 🔧 PSNR Function
# -------------------------------
def compute_psnr(img1, img2):
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10((255 ** 2) / mse)


# -------------------------------
# 🔧 SSIM Function
# -------------------------------
def compute_ssim(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    score, _ = ssim(gray1, gray2, full=True)
    return score


# -------------------------------
# 🌫️ Main Dehazing Function
# -------------------------------
def dcp_dehaze(input_img: NDArray[np.uint8], gt_img: NDArray[np.uint8] = None, **kwargs) -> NDArray[np.uint8]:
    """
    DCP Dehazing with PSNR & SSIM evaluation

    Parameters:
    -----------
    input_img : hazy image
    gt_img    : ground truth image (optional, for PSNR/SSIM)
    """

    img = input_img.astype(np.float64)

    patch_size = kwargs.get("patch_size", (15, 15))
    print(f"Patch Size: {patch_size}")

    # -------------------------------
    # 1. Dark Channel
    # -------------------------------
    print("\nEstimating dark channel...")
    dc = get_dark_channel(img, patch_size)

    # -------------------------------
    # 2. Atmospheric Light
    # -------------------------------
    print("\nEstimating atmospheric light...")
    A = get_A(dc, img, kwargs.get("topp", 0.1))

    # -------------------------------
    # 3. Transmission Map
    # -------------------------------
    print("\nEstimating transmission map...")
    tmap = get_t(
        img, A, patch_size,
        kwargs.get("t_mode", "mul"),
        kwargs.get("omega", 0.9),
        kwargs.get("rho", 0.12)
    )

    # -------------------------------
    # 4. Refinement
    # -------------------------------
    print("\nTransmission map refinement...")
    tmap_ref = refine_tmap(img, tmap, kwargs.get("r_mode", "guided_filter"), kwargs)
    tmap_ref = np.clip(tmap_ref, 0, 1)

    # -------------------------------
    # 5. Reconstruction
    # -------------------------------
    print("\nRecovering...")
    output = reconstruct(
        img, A, tmap_ref,
        kwargs.get("t0", 0.1),
        kwargs.get("color_correct", False)
    )

    output = np.clip(output, 0, 255).astype(np.uint8)

    print("\nFinish!")

    # -------------------------------
    # 6. Evaluation (NEW)
    # -------------------------------
    if gt_img is not None:
        if gt_img.shape != output.shape:
            raise ValueError("Ground truth and output image must have same dimensions.")

        psnr_val = compute_psnr(output, gt_img)
        ssim_val = compute_ssim(output, gt_img)

        print("\n Evaluation Metrics:")
        print(f"PSNR: {psnr_val:.2f} dB")
        print(f"SSIM: {ssim_val:.4f}")

    # -------------------------------
    # 7. Visualization
    # -------------------------------
    if kwargs.get("verbose", False):
        cv2.imshow("Transmission Map", tmap_ref)
        cv2.imshow("Scene Depth", scene_depth(tmap_ref))
        cv2.waitKey()
        cv2.destroyAllWindows()

    return output