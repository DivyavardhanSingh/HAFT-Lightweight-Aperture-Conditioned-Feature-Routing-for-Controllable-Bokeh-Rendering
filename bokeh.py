import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torchvision import transforms
import torchvision.transforms.functional as TF
from PIL import Image
import json
from tqdm import tqdm
import lpips
import random
import numpy as np

# ---------------------------------------------------------
# 1. CONFIGURATION (Optimized for 6GB VRAM)
# ---------------------------------------------------------
CONFIG = {
    "img_size": 512,           # Paper Standard
    "batch_size": 1,           # Physical batch size for 6GB VRAM
    "accum_steps": 4,          # Simulates Batch Size 4
    "lr": 2e-4,
    "epochs": 100,
    "workers": 0,              # Windows stability
    "lpips_net": "vgg",        # Paper standard
    "data_root": "dataset/RealBokeh_3MP", 
    
    "model_args": {
        "u_width": 32,
        "u_depth": 2,
        "embed_dims": [192, 192, 192, 192],
        "depths": [6, 6, 6, 6],
        "num_heads": [6, 6, 6, 6],
        "mlp_ratios": [2, 2, 2, 2],
        "in_chans": 3
    }
}

# ---------------------------------------------------------
# 2. SETUP
# ---------------------------------------------------------
sys.path.append(os.getcwd())

try:
    from method.model import Bokehlicious
except ImportError:
    print("❌ Error: Ensure you are running from the Bokehlicious root folder.")
    sys.exit()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    print(f"✅ Hardware: {torch.cuda.get_device_name(0)}")
else:
    print(f"⚠️ Hardware: CPU (CUDA not available)")

# ---------------------------------------------------------
# 3. DATASET CLASS (Fixed for Numeric GT filenames & Maps)
# ---------------------------------------------------------
class LocalBokehDataset(Dataset):
    def __init__(self, root_dir, split="train", img_size=512):
        self.root = os.path.join(root_dir, split)
        self.img_size = img_size
        self.split = split
        
        self.meta_dir = os.path.join(self.root, "metadata")
        
        print(f"🔍 Loading metadata from: {self.meta_dir}")
        
        self.samples = []
        if os.path.exists(self.meta_dir):
             json_files = [f for f in os.listdir(self.meta_dir) if f.endswith('.json')]
             # Sort to ensure deterministic order
             json_files.sort()
             
             for jf in json_files:
                 try:
                     with open(os.path.join(self.meta_dir, jf), 'r') as f:
                         meta = json.load(f)
                     
                     src_path = os.path.join(self.root, meta['source_image'])
                     
                     targets = meta['target_images']
                     avs = meta['target_avs']
                     
                     for i, tgt_rel in enumerate(targets):
                         tgt_path = os.path.join(self.root, tgt_rel)
                         av = float(avs[i])
                         self.samples.append({
                             "source": src_path,
                             "target": tgt_path,
                             "aperture": av
                         })
                 except Exception as e:
                     # print(f"Error parsing {jf}: {e}")
                     pass
        
        print(f"✅ Found {len(self.samples)} training samples in {split} split.")
        self.to_tensor = transforms.ToTensor()

    def get_pos_map(self, w, h):
        if w > h:
            crop_dist = (1 - (h / w)) / 2
            x_lin = torch.linspace(0, 1, w)
            y_lin = torch.linspace(1 - crop_dist, crop_dist, h)
            return torch.meshgrid(x_lin, y_lin, indexing='xy')
        elif w < h:
            crop_dist = (1 - (w / h)) / 2
            x_lin = torch.linspace(crop_dist, 1 - crop_dist, w)
            y_lin = torch.linspace(1, 0, h)
            return torch.meshgrid(x_lin, y_lin, indexing='xy')
        else:  # w == h
            x_lin = torch.linspace(0, 1, w)
            y_lin = torch.linspace(1, 0, h)
            return torch.meshgrid(x_lin, y_lin, indexing='xy')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load Images
        try:
            sharp = Image.open(sample['source']).convert('RGB')
            bokeh = Image.open(sample['target']).convert('RGB')
        except Exception as e:
            # print(f"Error loading {sample['source']} or {sample['target']}: {e}")
            # Return a dummy or random other sample? 
            # Ideally we shouldn't fail, but let's just return the next one
            return self.__getitem__((idx + 1) % len(self))
            
        aperture = sample['aperture']

        # Aperture Embedding (Standard NTIRE: 2.0 / aperture)
        ap_embedding = 2.0 / (aperture if aperture > 0 else 1.0)

        # Generate Full Maps (Pos & Strength)
        w, h = sharp.size
        # get_pos_map returns tuple of tensors (X, Y)
        pos_map_x, pos_map_y = self.get_pos_map(w, h)
        pos_map = torch.cat((pos_map_x.unsqueeze(0), pos_map_y.unsqueeze(0)), dim=0) # 2xHxW
        
        bokeh_map = torch.full((1, h, w), ap_embedding, dtype=torch.float32)

        # Convert Images to Tensor
        sharp_t = self.to_tensor(sharp)
        bokeh_t = self.to_tensor(bokeh)

        # Augmentation (Random Crop on ALL tensors)
        if self.split == "train":
            # get_params expects PIL, but we need sizes. sharp is PIL.
            i, j, h_crop, w_crop = transforms.RandomCrop.get_params(sharp, output_size=(self.img_size, self.img_size))
            
            sharp_t = TF.crop(sharp_t, i, j, h_crop, w_crop)
            bokeh_t = TF.crop(bokeh_t, i, j, h_crop, w_crop)
            pos_map = TF.crop(pos_map, i, j, h_crop, w_crop)
            bokeh_map = TF.crop(bokeh_map, i, j, h_crop, w_crop)

            if random.random() > 0.5:
                sharp_t = TF.hflip(sharp_t)
                bokeh_t = TF.hflip(bokeh_t)
                pos_map = TF.hflip(pos_map)
                bokeh_map = TF.hflip(bokeh_map)
                
            if random.random() > 0.5:
                # Vertical flip: see notes on pos_map in thought process. 
                # Assuming simple geometric flip is consistent with "looking at inverted image".
                sharp_t = TF.vflip(sharp_t)
                bokeh_t = TF.vflip(bokeh_t)
                pos_map = TF.vflip(pos_map)
                bokeh_map = TF.vflip(bokeh_map)
        else:
            sharp_t = TF.center_crop(sharp_t, (self.img_size, self.img_size))
            bokeh_t = TF.center_crop(bokeh_t, (self.img_size, self.img_size))
            pos_map = TF.center_crop(pos_map, (self.img_size, self.img_size))
            bokeh_map = TF.center_crop(bokeh_map, (self.img_size, self.img_size))

        return {
            "input": sharp_t,
            "target": bokeh_t,
            "aperture": torch.tensor(ap_embedding, dtype=torch.float32), 
            "pos_map": pos_map,
            "bokeh_strength_map": bokeh_map
        }

# ---------------------------------------------------------
# 4. TRAINING LOOP
# ---------------------------------------------------------
def train():
    print(f"⏳ Loading local dataset from {CONFIG['data_root']}...")
    train_set = LocalBokehDataset(CONFIG['data_root'], split="train", img_size=CONFIG["img_size"])
    
    if len(train_set) == 0:
        print("❌ Error: Training set is empty. Check folder naming or numeric ID matching.")
        return

    train_loader = DataLoader(
        train_set, 
        batch_size=CONFIG["batch_size"], 
        shuffle=True, 
        num_workers=CONFIG["workers"],
        pin_memory=True
    )
    
    print(f"🏗️ Initializing Model...")
    model = Bokehlicious(**CONFIG["model_args"]).to(device)

    print("🎨 Loading LPIPS Loss...")
    lpips_loss = lpips.LPIPS(net=CONFIG["lpips_net"]).to(device).eval()
    l1_loss = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=1e-4)
    
    use_amp = device.type == 'cuda'
    scaler = GradScaler('cuda') if use_amp else None

    os.makedirs("checkpoints", exist_ok=True)
    print("🚀 Starting Training...")

    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Ep {epoch}/{CONFIG['epochs']}")
        for i, batch in enumerate(pbar):
            inp = batch["input"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)
            ap  = batch["aperture"].to(device, non_blocking=True)
            pos = batch["pos_map"].to(device, non_blocking=True)
            b_map = batch["bokeh_strength_map"].to(device, non_blocking=True)

            if use_amp:
                with autocast('cuda'):
                    pred = model(inp, bokeh_strength=ap, pos_map=pos, bokeh_strength_map=b_map)
                    loss = l1_loss(pred, tgt) + (0.1 * lpips_loss(pred * 2 - 1, tgt * 2 - 1).mean())
                    loss = loss / CONFIG["accum_steps"]
                
                scaler.scale(loss).backward()
                
                if (i + 1) % CONFIG["accum_steps"] == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                pred = model(inp, bokeh_strength=ap, pos_map=pos, bokeh_strength_map=b_map)
                loss = l1_loss(pred, tgt) + (0.1 * lpips_loss(pred * 2 - 1, tgt * 2 - 1).mean())
                loss = loss / CONFIG["accum_steps"]
                
                loss.backward()
                
                if (i + 1) % CONFIG["accum_steps"] == 0:
                    optimizer.step()
                    optimizer.zero_grad()

            batch_loss = loss.item() * CONFIG["accum_steps"]
            epoch_loss += batch_loss
            pbar.set_postfix({"Loss": f"{batch_loss:.4f}"})

        torch.save(model.state_dict(), f"checkpoints/bokeh_ep{epoch}.pth")
        print(f"💾 Saved epoch {epoch}")

if __name__ == '__main__':
    train()