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

# Import base model and new HAFT utilities
from method.model import Bokehlicious
from method.nn_util import ApertureEncoder, FocalPriorGenerator, FusionStem
from method.blocks import ResidualBlock
from torch.nn import LayerNorm

# ---------------------------------------------------------
# 1. HAFT WRAPPER MODEL
# ---------------------------------------------------------
class HAFT_Bokehlicious(Bokehlicious):
    def __init__(self, d_embed=64, use_refinement=True, **kwargs):
        super().__init__(**kwargs)
        self.d_embed = d_embed
        self.use_refinement = use_refinement
        
        # Phase 1: Aperture Encoder
        self.aperture_encoder = ApertureEncoder(d_embed=self.d_embed)
        
        # Phase 2: Refinement Head
        if self.use_refinement:
            self.prior_gen = FocalPriorGenerator()
            self.fusion_stem = FusionStem(base_channels=3, rgb_channels=3, prior_channels=3, d_model=64)
            # Reusing your own ResidualBlock as the Refinement Transformer!
            self.refinement_blocks = ResidualBlock(
                embed_dim=64, embed_dim_next=64, depth=2, num_heads=2, 
                init_value=2, heads_range=6, ffn_dim=128, norm_layer=LayerNorm, use_pos_map=False
            )
            self.refinement_out = nn.Conv2d(64, self.in_chans, kernel_size=3, padding=1)

    def forward(self, source, bokeh_strength=None, pos_map=None, bokeh_strength_map=None, depth=None, mask=None, **kwargs):
        # 1. Generate Aperture Embedding (e_f)
        f_val = bokeh_strength.view(-1, 1) if bokeh_strength is not None else torch.ones(source.shape[0], 1).to(source.device)
        e_f = self.aperture_encoder(f_val)

        # --- Base CNN Forward Pass ---
        self.mean = self.mean.type_as(source)
        source_mean = (source - self.mean) * self.img_range

        x = torch.cat((source_mean, pos_map), dim=1) if self.in_stage_use_pos_map else source
        x = torch.cat((x, bokeh_strength_map), dim=1) if self.in_stage_use_bokeh_strength_map else x

        x = self.in_stage(x)
        x = self.in_stage_2(x)

        encs = []
        for encoder, down, use_pos_map_e, depth_lvl in zip(self.encoders, self.downs, self.enc_blks_use_pos_map, range(0, self.u_depth)):
            pos_map_e = torch.nn.functional.interpolate(pos_map, scale_factor=1 / 2 ** depth_lvl, mode='bilinear') if pos_map is not None else None
            for blk in encoder:
                x = blk(x, pos_map=pos_map_e, e_f=e_f) # <-- Passed e_f to BlockMod
            encs.append(x)
            x = down(x)

        x_prep = self.conv_prep(x)
        pos_map_t = torch.nn.functional.interpolate(pos_map, scale_factor=1 / 2 ** self.u_depth, mode='bilinear') if self.positional_dfe else None
        
        # Deep Feature Extraction
        x_after_body = self.forward_features(x_prep, bokeh_strength=bokeh_strength, pos_map=pos_map_t)
        res = self.conv_after_body(x_after_body) + x_prep

        res = torch.cat((res, pos_map_t), dim=1) if self.positional_conv_last else res
        x = x + self.conv_last(res)

        for decoder, up, skip, enc_skip, use_pos_map_d, depth_lvl in zip(self.decoders, self.ups, self.skips, encs[::-1], self.dec_blks_use_pos_map, range(0, self.u_depth).__reversed__()):
            pos_map_d = torch.nn.functional.interpolate(pos_map, scale_factor=1 / 2 ** depth_lvl, mode='bilinear') if use_pos_map_d else None
            x = up(x)
            x = skip(x, enc_skip)
            for blk in decoder:
                x = blk(x, pos_map=pos_map_d, e_f=e_f) # <-- Passed e_f to BlockMod

        x = torch.cat((x, pos_map), dim=1) if self.out_stage_use_pos_map else x
        x = self.out_stage(x)
        base_out = (x / self.img_range + self.mean) + source

        # --- HAFT Refinement Pass ---
        if self.use_refinement and depth is not None and mask is not None:
            F_map, W_focus = self.prior_gen(depth, mask)
            fused = self.fusion_stem(base_out, source, depth, mask, F_map)
            
            fused_size = (fused.shape[2], fused.shape[3])
            
            # 1. Convert to (B, H, W, C) for the Transformer block
            fused_bhwc = fused.permute(0, 2, 3, 1)
            
            # 2. Pass through refinement blocks
            refined_features_bhwc = self.refinement_blocks(fused_bhwc, fused_size, pos_map=None, att_range_factor=bokeh_strength)
            
            # 3. Convert back to (B, C, H, W) for the final Convolution
            refined_features = refined_features_bhwc.permute(0, 3, 1, 2)
            
            refinement_delta = self.refinement_out(refined_features)
            
            # Blend based on focus: Keep sharp areas sharp, heavily refine blurry areas
            final_out = base_out + (refinement_delta * (1 - W_focus))
            return final_out
        
        return base_out


# ---------------------------------------------------------
# 2. CONFIGURATION (Small.pt backbone + 6GB VRAM safety)
# ---------------------------------------------------------
CONFIG = {
    "img_size": 256,           
    "batch_size": 1,           
    "accum_steps": 4,          
    "lr": 1e-5,                
    "epochs": 50,
    "workers": 0,              
    "data_root": "dataset/RealBokeh_3MP", 
    
    "model_args": {
        "u_width": 16,                         
        "u_depth": 2,
        "embed_dims": [96, 96, 96],            
        "depths": [3, 3, 3],                   
        "num_heads": [3, 3, 3],                
        "mlp_ratios": [2, 2, 2],
        "in_chans": 3,
        
        # --- ADD THESE FLAGS TO FIX THE SIZE MISMATCH ---
        "in_stage_use_bokeh_strength_map": True,
        "positional_dfe": True,
        "positional_conv_last": True
    }
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------
# 3. REAL DATASET (Loading RGB, Depth, and Masks)
# ---------------------------------------------------------
class LocalBokehDataset(Dataset):
    def __init__(self, root_dir, split="train", img_size=256):
        self.root = os.path.join(root_dir, split)
        self.img_size = img_size
        self.split = split
        self.meta_dir = os.path.join(self.root, "metadata")
        self.to_tensor = transforms.ToTensor()
        
        self.samples = []
        if os.path.exists(self.meta_dir):
            json_files = sorted([f for f in os.listdir(self.meta_dir) if f.endswith('.json')])
            for jf in json_files:
                try:
                    with open(os.path.join(self.meta_dir, jf), 'r') as f:
                        meta = json.load(f)
                    src_path = os.path.join(self.root, meta['source_image'])
                    
                    for i, tgt_rel in enumerate(meta['target_images']):
                        tgt_path = os.path.join(self.root, tgt_rel)
                        self.samples.append({
                            "source": src_path,
                            "target": tgt_path,
                            "aperture": float(meta['target_avs'][i])
                        })
                except Exception:
                    pass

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
        else:
            x_lin = torch.linspace(0, 1, w)
            y_lin = torch.linspace(1, 0, h)
            return torch.meshgrid(x_lin, y_lin, indexing='xy')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 1. Load Images
        sharp = Image.open(sample['source']).convert('RGB')
        bokeh = Image.open(sample['target']).convert('RGB')
        
        # 2. Derive Depth and Mask Paths
        base_name = os.path.splitext(os.path.basename(sample['source']))[0]
        depth_path = os.path.join(self.root, "depth", base_name + ".png")
        mask_path = os.path.join(self.root, "mask", base_name + ".png")
        
        # Load Depth & Mask as Grayscale ('L')
        depth_img = Image.open(depth_path).convert('L')
        mask_img = Image.open(mask_path).convert('L')

        aperture = sample['aperture']
        ap_embedding = 2.0 / (aperture if aperture > 0 else 1.0)

        # 3. Positional Maps
        w, h = sharp.size
        pos_map_x, pos_map_y = self.get_pos_map(w, h)
        pos_map = torch.cat((pos_map_x.unsqueeze(0), pos_map_y.unsqueeze(0)), dim=0)
        bokeh_map = torch.full((1, h, w), ap_embedding, dtype=torch.float32)

        # 4. Convert to Tensors
        sharp_t = self.to_tensor(sharp)
        bokeh_t = self.to_tensor(bokeh)
        depth_t = self.to_tensor(depth_img)
        mask_t = self.to_tensor(mask_img)

        # 5. Cropping & Augmentation (Ensuring strict alignment across ALL maps)
        if self.split == "train":
            i, j, h_crop, w_crop = transforms.RandomCrop.get_params(sharp, output_size=(self.img_size, self.img_size))
            sharp_t = TF.crop(sharp_t, i, j, h_crop, w_crop)
            bokeh_t = TF.crop(bokeh_t, i, j, h_crop, w_crop)
            pos_map = TF.crop(pos_map, i, j, h_crop, w_crop)
            bokeh_map = TF.crop(bokeh_map, i, j, h_crop, w_crop)
            depth_t = TF.crop(depth_t, i, j, h_crop, w_crop)
            mask_t = TF.crop(mask_t, i, j, h_crop, w_crop)

            if random.random() > 0.5:
                sharp_t = TF.hflip(sharp_t)
                bokeh_t = TF.hflip(bokeh_t)
                pos_map = TF.hflip(pos_map)
                bokeh_map = TF.hflip(bokeh_map)
                depth_t = TF.hflip(depth_t)
                mask_t = TF.hflip(mask_t)
                
            if random.random() > 0.5:
                sharp_t = TF.vflip(sharp_t)
                bokeh_t = TF.vflip(bokeh_t)
                pos_map = TF.vflip(pos_map)
                bokeh_map = TF.vflip(bokeh_map)
                depth_t = TF.vflip(depth_t)
                mask_t = TF.vflip(mask_t)
        else:
            sharp_t = TF.center_crop(sharp_t, (self.img_size, self.img_size))
            bokeh_t = TF.center_crop(bokeh_t, (self.img_size, self.img_size))
            pos_map = TF.center_crop(pos_map, (self.img_size, self.img_size))
            bokeh_map = TF.center_crop(bokeh_map, (self.img_size, self.img_size))
            depth_t = TF.center_crop(depth_t, (self.img_size, self.img_size))
            mask_t = TF.center_crop(mask_t, (self.img_size, self.img_size))

        return {
            "input": sharp_t,
            "target": bokeh_t,
            "aperture": torch.tensor(ap_embedding, dtype=torch.float32), 
            "pos_map": pos_map,
            "bokeh_strength_map": bokeh_map,
            "depth": depth_t,
            "mask": mask_t
        }
# ---------------------------------------------------------
# 4. MEMORY-OPTIMIZED TRAINING LOOP
# ---------------------------------------------------------
def train():
    print(f"✅ Hardware: {torch.cuda.get_device_name(0)}" if device.type == "cuda" else "⚠️ CPU Mode")
    
    train_set = LocalBokehDataset(CONFIG['data_root'], split="train", img_size=CONFIG["img_size"])
    train_loader = DataLoader(train_set, batch_size=CONFIG["batch_size"], shuffle=True, pin_memory=True)
    
    print(f"🏗️ Initializing HAFT Model (Small Backbone)...")
    model = HAFT_Bokehlicious(**CONFIG["model_args"], use_refinement=True).to(device)

    # ---------------------------------------------------------
    # RESUME FROM LATEST CHECKPOINT (Or load backbone)
    # ---------------------------------------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_dir = os.path.join(script_dir, "checkpoints")
    
    latest_epoch = 0
    weight_path = os.path.join(checkpoint_dir, "small.pt") # Default backbone
    
    if os.path.exists(checkpoint_dir):
        # Find all haft_small_epX.pth files
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.startswith("haft_small_ep") and f.endswith(".pth")]
        if checkpoints:
            # Extract epoch numbers and find the max
            epochs = [int(f.replace("haft_small_ep", "").replace(".pth", "")) for f in checkpoints]
            latest_epoch = max(epochs)
            weight_path = os.path.join(checkpoint_dir, f"haft_small_ep{latest_epoch}.pth")

    if os.path.exists(weight_path):
        is_backbone = "small.pt" in os.path.basename(weight_path)
        print(f"📡 Loading weights from: {weight_path}")
        try:
            state_dict = torch.load(weight_path, map_location=device)
            model_dict = model.state_dict()
            
            # Filter out keys that aren't in the model or have mismatched shapes
            filtered_dict = {}
            for k, v in state_dict.items():
                if k in model_dict:
                    if v.shape == model_dict[k].shape:
                        filtered_dict[k] = v
                    else:
                        print(f"⚠️ Skipping '{k}': shape mismatch ({v.shape} vs {model_dict[k].shape})")
                else:
                    if not is_backbone: # Only warn for checkpoints, not backbone
                        print(f"ℹ️ Skipping '{k}': not in model")

            model.load_state_dict(filtered_dict, strict=False)
            
            if is_backbone:
                print(f"✅ Successfully loaded backbone.")
            else:
                print(f"🚀 Resuming HAFT training from Epoch {latest_epoch}")
        except Exception as e:
            print(f"❌ Error loading weights: {e}")
            raise e
    else:
        print(f"⚠️ Warning: Could not find {weight_path}. Training from scratch.")


    # FREEZE BASE CNN (Crucial Phase 1 step)
    for name, param in model.named_parameters():
        if "refinement" not in name and "aperture_encoder" not in name and "film" not in name:
            param.requires_grad = False
            
    # Optimizer only updates the un-frozen parameters
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=CONFIG["lr"])
    
    l1_loss = nn.L1Loss()
    lpips_loss = lpips.LPIPS(net="vgg").to(device).eval()
    scaler = GradScaler('cuda')

    print(f"🚀 Starting/Resuming HAFT Training Phase 1 (Epoch {latest_epoch + 1})...")
    for epoch in range(latest_epoch + 1, CONFIG["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Ep {epoch}/{CONFIG['epochs']}")
        
        for i, batch in enumerate(pbar):
            inp = batch["input"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)
            ap = batch["aperture"].to(device, non_blocking=True)
            pos = batch["pos_map"].to(device, non_blocking=True)
            b_map = batch["bokeh_strength_map"].to(device, non_blocking=True)
            depth = batch["depth"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            with autocast('cuda'):
                pred = model(inp, bokeh_strength=ap, pos_map=pos, bokeh_strength_map=b_map, depth=depth, mask=mask)
                loss = l1_loss(pred, tgt) + (0.1 * lpips_loss(pred * 2 - 1, tgt * 2 - 1).mean())
                loss = loss / CONFIG["accum_steps"]
            
            scaler.scale(loss).backward()
            
            if (i + 1) % CONFIG["accum_steps"] == 0:
                # --- NEW: Unscale and Clip Gradients to prevent NaN ---
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                # ------------------------------------------------------
                
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            pbar.set_postfix({"Loss": f"{loss.item() * CONFIG['accum_steps']:.4f}"})

        os.makedirs("checkpoints", exist_ok=True)
        torch.save(model.state_dict(), f"checkpoints/haft_small_ep{epoch}.pth")

if __name__ == '__main__':
    train()