# Image Dehazing: Dark Channel Prior vs FFA-Net

College mini project comparing two single-image dehazing methods on the same hazy images, and extending the deep-learning method to video.

| Method | Type | Paper |
|---|---|---|
| Dark Channel Prior (DCP) | Classical, prior-based | He, Sun & Tang, [Single Image Haze Removal Using Dark Channel Prior](https://ieeexplore.ieee.org/document/5567108), TPAMI 2010 |
| FFA-Net | Deep learning (CNN with feature attention) | Qin et al., [FFA-Net: Feature Fusion Attention Network for Single Image Dehazing](https://arxiv.org/abs/1911.07559), AAAI 2020 |

## Repository layout

```
dcp-dehaze/          Dark Channel Prior
  dcp_dehaze/        algorithm code (dark channel, atmospheric light, transmission, refinement)
  example.py         runs DCP on every image in test-images/ and reports time, PSNR, SSIM
  test-images/       hazy inputs
  results/           dehazed outputs
ffa-net/             FFA-Net
  net/               model, training and test code
  net/test_imgs/     indoor hazy inputs      -> net/pred_FFA_its/
  net/outdoor/       outdoor hazy inputs     -> net/pred_FFA_ots/
  net/frame.ipynb    splits a video into frames
  net/combine.ipynb  joins dehazed frames back into a video
```

## Running DCP

```shell
cd dcp-dehaze
pip install numpy opencv-python scipy scikit-image
python example.py
```

Outputs are written to `results/`. To get PSNR and SSIM, put the clear reference images in a `ground-truth/` folder using the same file names as the inputs.

## Running FFA-Net

1. Install PyTorch, torchvision, numpy, matplotlib and Pillow.
2. Download the pretrained weights (`its_train_ffa_3_19.pk` and `ots_train_ffa_3_19.pk`) from the original authors' [Google Drive](https://drive.google.com/drive/folders/19_lSUPrpLDZl9AyewhHBsHidZEpTMIV5?usp=sharing) and place them in `ffa-net/net/trained_models/`.
3. Run:

```shell
cd ffa-net/net
python test.py --task=its --test_imgs=test_imgs    # indoor model
python test.py --task=ots --test_imgs=outdoor      # outdoor model
```

Outputs are written to `pred_FFA_its/` and `pred_FFA_ots/`.

## Video dehazing

1. `frame.ipynb` splits the hazy video into `frames/`.
2. `python test.py --task=ots --test_imgs=frames` dehazes each frame.
3. `combine.ipynb` joins the dehazed frames into `final_video.mp4`.

Sample input and output: [24_hazy_video.mp4](ffa-net/net/24_hazy_video.mp4) and [final_video.mp4](ffa-net/net/final_video.mp4).

## Credits

This project builds on two open-source implementations:

- DCP code: [mingyang-tu/dcp-dehaze](https://github.com/mingyang-tu/dcp-dehaze), MIT licence (see [dcp-dehaze/LICENCE](dcp-dehaze/LICENCE)).
- FFA-Net code and pretrained weights: the official implementation, [zhilin007/FFA-Net](https://github.com/zhilin007/FFA-Net).

Work added for this project: the batch evaluation script with PSNR/SSIM and timing for DCP, CPU-compatible FFA-Net testing, the video frame pipeline, and the comparison of both methods.
