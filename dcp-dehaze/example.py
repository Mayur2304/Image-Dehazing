from numpy.typing import NDArray
import cv2
import time
import os
import numpy as np
from skimage.metrics import structural_similarity as ssim

from dcp_dehaze import dcp_dehaze


# -------------------------------
# Resize Function
# -------------------------------
def resize(img: NDArray, max_size: int) -> NDArray:
    M = max(img.shape)
    ratio = float(max_size) / float(M)
    if M > max_size:
        img = cv2.resize(img, (0, 0), fx=ratio, fy=ratio)
    return img


# -------------------------------
# PSNR
# -------------------------------
def compute_psnr(img1, img2):
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10((255 ** 2) / mse)


# -------------------------------
# SSIM
# -------------------------------
def compute_ssim(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    score, _ = ssim(gray1, gray2, full=True)
    return score


# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":

    input_folder = "./test-images"
    gt_folder = "./ground-truth"   # optional (can be empty)
    output_folder = "./results"

    os.makedirs(output_folder, exist_ok=True)

    image_files = [f for f in os.listdir(input_folder)
                   if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    print(f"\nTotal Images Found: {len(image_files)}")

    total_time = 0
    total_psnr = 0
    total_ssim = 0
    count_metrics = 0

    for img_name in image_files:

        print(f"\nProcessing: {img_name}")

        input_path = os.path.join(input_folder, img_name)
        gt_path = os.path.join(gt_folder, img_name)

        # Read input
        img = cv2.imread(input_path)
        if img is None:
            print("Failed to read input image")
            continue

        img = resize(img, 600)

        # Read GT (if exists)
        gt = None
        if os.path.exists(gt_path):
            gt = cv2.imread(gt_path)
            if gt is not None:
                # FIX: match GT size with input image
                gt = cv2.resize(gt, (img.shape[1], img.shape[0]))

        start = time.time()

        # Run dehazing
        dehaze = dcp_dehaze(img)

        end = time.time()
        elapsed = end - start
        total_time += elapsed

        print(f"Time: {elapsed:.4f} s")

        # -------------------------------
        # Evaluation (only if GT exists)
        # -------------------------------
        if gt is not None:
            psnr_val = compute_psnr(dehaze, gt)
            ssim_val = compute_ssim(dehaze, gt)

            print(f"PSNR: {psnr_val:.2f} dB")
            print(f"SSIM: {ssim_val:.4f}")

            total_psnr += psnr_val
            total_ssim += ssim_val
            count_metrics += 1
        else:
            print("No Ground Truth found → Skipping PSNR/SSIM")

        # -------------------------------
        # Save output
        # -------------------------------
        output_path = os.path.join(output_folder, f"dehazed_{img_name}")
        cv2.imwrite(output_path, dehaze)

        print(f"Saved: {output_path}")

    # -------------------------------
    # Final Stats
    # -------------------------------
    print("\nAll images processed!")

    if len(image_files) > 0:
        print(f"\nAverage Time per Image: {total_time / len(image_files):.4f} s")

    if count_metrics > 0:
        print(f"\nAverage PSNR: {total_psnr / count_metrics:.2f} dB")
        print(f"Average SSIM: {total_ssim / count_metrics:.4f}")
    else:
        print("\nNo evaluation metrics computed (no GT images found)")