import os
import cv2
import numpy as np
from glob import glob
import albumentations as A

# ================================
# SETTINGS
# ================================
INPUT_FOLDER = "../dataset/train"  # <-- change this
OUTPUT_FOLDER = "../dataset/aug_previews"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load 20 images
image_paths = sorted(glob(os.path.join(INPUT_FOLDER, "*.jpg")))[:20]
images = [cv2.imread(p) for p in image_paths]

# ================================
# GRID SAVER (4x4) - Output: 2000x1000
# ================================
def save_grid(img_list, filename):
    grid_size = 4
    cell_w, cell_h = 500, 250  # 500x250 per cell (2:1 ratio) = 2000x1000 total grid
    grid = np.zeros((cell_h * grid_size, cell_w * grid_size, 3), dtype=np.uint8)

    idx = 0
    for r in range(grid_size):
        for c in range(grid_size):
            if idx < len(img_list):
                # Resize image to cell_w x cell_h (maintains 2:1 aspect ratio)
                resized = cv2.resize(img_list[idx], (cell_w, cell_h), interpolation=cv2.INTER_AREA)
                grid[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w] = resized
                idx += 1

    cv2.imwrite(os.path.join(OUTPUT_FOLDER, filename), grid)

# ================================
# SIMPLE WRAPPER
# ================================
def apply_aug(aug, name):
    out = [aug(image=img)["image"] for img in images[:16]]
    save_grid(out, f"{name}.png")



# ================================
# Fourier Amplitude Mix
# ================================
def fourier_amplitude_mix(imgA, imgB, alpha=0.7):
    A_fft = np.fft.fft2(imgA, axes=(0,1))
    B_fft = np.fft.fft2(imgB, axes=(0,1))

    A_amp, A_phase = np.abs(A_fft), np.angle(A_fft)
    B_amp = np.abs(B_fft)

    mixed_amp = alpha * A_amp + (1 - alpha) * B_amp

    mixed_fft = mixed_amp * np.exp(1j * A_phase)
    mixed_img = np.fft.ifft2(mixed_fft, axes=(0,1)).real
    mixed_img = np.clip(mixed_img, 0, 255).astype(np.uint8)
    return mixed_img




# ================================
# 0. BASELINE - Original Images
# ================================
save_grid(images[:16], "00_baseline_original.png")

# ================================
# 18 AUGMENTATIONS
# ================================

# 1 Flip Horizontal
apply_aug(A.HorizontalFlip(p=1), "flip_horizontal")

# 2 Flip Vertical
apply_aug(A.VerticalFlip(p=1), "flip_vertical")

# # 3 Small Rotation
# apply_aug(A.Rotate(limit=15, p=1), "rotation_small")

# 4 Color Jitter
apply_aug(A.ColorJitter(0.4,0.4,0.4,0.1, p=1), "color_jitter")

# # 5 Random Grayscale
# apply_aug(A.ToGray(p=1), "grayscale")

# # 6 Channel Dropout
# apply_aug(A.ChannelDropout(channel_drop_range=(1,1), p=1), "channel_dropout")

# 7 Gaussian Noise
apply_aug(A.GaussNoise(var_limit=(10.0, 50.0), mean=0, p=1), "gaussian_noise")

# 8 Gaussian Blur
apply_aug(A.GaussianBlur(blur_limit=7, p=1), "gaussian_blur")

# # 9 Cutout
# apply_aug(A.CoarseDropout(num_holes_range=(5, 5), hole_height_range=(80, 80), hole_width_range=(80, 80), p=1), "cutout")




# ============================================================
# MixUp worth trying later
# ============================================================
# # 10 MixUp (grid preview uses Fourier mix style to visualize)
# mixup_out = []
# for i in range(16):
#     A_img = images[i]
#     B_img = images[(i+5)%20]
#     lam = 0.5
#     mix_img = (lam * A_img + (1-lam) * B_img).astype(np.uint8)
#     mixup_out.append(mix_img)
# save_grid(mixup_out, "mixup.png")





# # 11 CutMix (rectangular patch)
# cutmix_out = []
# for i in range(16):
#     A_img = images[i].copy()
#     B_img = images[(i+3)%20]
#     h, w = A_img.shape[:2]
#     rx, ry = np.random.randint(0,w//2), np.random.randint(0,h//2)
#     rw, rh = w//4, h//4
#     A_img[ry:ry+rh, rx:rx+rw] = B_img[ry:ry+rh, rx:rx+rw]
#     cutmix_out.append(A_img)
# save_grid(cutmix_out, "cutmix.png")

# # 12 FMix (irregular mask)
# def create_fmix_mask(h, w):
#     mask = np.random.rand(h, w)
#     mask = cv2.GaussianBlur(mask, (101,101), 0)
#     mask = (mask > 0.5).astype(np.float32)
#     return mask

# fmix_out = []
# for i in range(16):
#     A_img = images[i]
#     B_img = images[(i+4)%20]
#     h, w = A_img.shape[:2]
#     mask = create_fmix_mask(h, w)
#     fmix = (mask[:,:,None]*A_img + (1-mask)[:,:,None]*B_img).astype(np.uint8)
#     fmix_out.append(fmix)
# save_grid(fmix_out, "fmix.png")

# ============================================================
# Fourier Mix worth trying later
# ============================================================

# # 13 Fourier Mix (style swap)
# f_out = []
# for i in range(16):
#     A_img = images[i]
#     B_img = images[(i+2)%20]
#     f_out.append(fourier_amplitude_mix(A_img, B_img))
# save_grid(f_out, "fourier_mix.png")

# 14 RandomShadow
apply_aug(A.RandomShadow(p=1), "random_shadow")

# 15 RandomFog
apply_aug(A.RandomFog(fog_coef_limit=(0.1, 0.2), p=1), "random_fog")


# 16 Sun Flare
# The "circle" appears too large because src_radius controls the main flare size (in px). Reduce this value for a smaller circle.
apply_aug(A.RandomSunFlare(flare_roi=(0, 0.6, 1, 1), num_flare_circles_lower=1, num_flare_circles_upper=2, src_radius=2, p=1), "sun_flare")

# 17 Random Rain
apply_aug(A.RandomRain(blur_value=3, p=1), "random_rain")

# # 18 Heavy Domain Randomization
# apply_aug(A.Compose([
#     A.HueSaturationValue(40,50,40,p=1),
#     A.RandomBrightnessContrast(0.6,0.6,p=1),
#     A.GaussianBlur(blur_limit=11,p=1),
#     A.GaussNoise(var_limit=(50.0, 150.0), mean=0, p=1),
#     A.RandomFog(fog_coef_limit=(0.1, 0.4), p=0.7),
# ]), "domain_randomization")





print("DONE! 19 files saved (1 baseline + 18 augmentations) in:", OUTPUT_FOLDER)
