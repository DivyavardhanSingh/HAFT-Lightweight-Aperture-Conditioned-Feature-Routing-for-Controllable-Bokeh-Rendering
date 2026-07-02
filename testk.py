import os
import torch
import cv2
import numpy as np
from tqdm import tqdm
from torchvision.transforms import Compose

print("Loading MiDaS Depth Estimator...")
# Using MiDaS_small for fast processing on your laptop
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
midas.to(device)
midas.eval()

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform

DATA_ROOT = "dataset/RealBokeh_3MP"
SPLITS = ["train", "validation", "test"]

def create_center_focal_mask(h, w):
    """Generates a soft center-weighted mask assuming the center is in focus"""
    Y, X = np.ogrid[:h, :w]
    center_y, center_x = h / 2, w / 2
    dist_from_center = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
    max_dist = np.sqrt(center_x**2 + center_y**2)
    
    # 1.0 at center, fading out to 0.0
    mask = 1.0 - (dist_from_center / max_dist)
    # Threshold to make it a clear mask for the main subject
    mask = np.where(mask > 0.6, 1.0, 0.0).astype(np.float32)
    return mask

for split in SPLITS:
    in_dir = os.path.join(DATA_ROOT, split, "in")
    depth_dir = os.path.join(DATA_ROOT, split, "depth")
    mask_dir = os.path.join(DATA_ROOT, split, "mask")
    
    if not os.path.exists(in_dir):
        print(f"⚠️ Directory not found: {in_dir}")
        continue

    # Create the new folders
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    
    # Check all files and ignore case sensitivity for the extension
    all_files = os.listdir(in_dir)
    images = [f for f in all_files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if len(images) == 0:
        print(f"\n⚠️ Found 0 images in {in_dir}.")
        print(f"What the script actually sees in this folder: {all_files[:10]}")
        continue

    print(f"\nProcessing {len(images)} images in '{split}' split...")
    
    for img_name in tqdm(images):
        img_path = os.path.join(in_dir, img_name)
        
        # Load image for MiDaS
        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not read {img_path}")
            continue
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # 1. Generate Depth Map
        input_batch = transform(img).to(device)
        with torch.no_grad():
            prediction = midas(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth_map = prediction.cpu().numpy()
        # Normalize depth map to 0-255 for saving as image
        depth_map = cv2.normalize(depth_map, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # 2. Generate Focal Mask
        focal_mask = create_center_focal_mask(h, w)
        focal_mask_img = (focal_mask * 255).astype(np.uint8)

        # Save them
        save_name = os.path.splitext(img_name)[0] + ".png"
        cv2.imwrite(os.path.join(depth_dir, save_name), depth_map)
        cv2.imwrite(os.path.join(mask_dir, save_name), focal_mask_img)

print("\n✅ Dataset physical priors generated successfully!")