# HAFT — SOTA Improvement Ideas (Beyond Phase 1)

> Reference document for techniques to beat SOTA bokeh rendering without adding heavy training cost.

---

## Training Phases Overview

```
Phase 1 (Current)   →  Phase 2              →  Phase 3
─────────────────      ─────────────────       ─────────────────
🔒 Freeze backbone     🔓 Unfreeze all         🎨 Polish
✅ Train HAFT only     📉 Low backbone LR      📐 Higher resolution
🎯 Learn aperture      🤝 Joint adaptation     🖼️ Perceptual losses
   & depth control
```

### Phase 2: Fine-Tuning
- Unfreeze the backbone with a **very low learning rate** (~1e-6) while keeping HAFT modules at normal LR (~1e-5).
- Allows the backbone to gently adapt to cooperate with the new HAFT modules.

### Phase 3: Perceptual Fine-Tuning
- Increase resolution (256 → 512+), add adversarial/GAN loss, heavier LPIPS weighting.

---

## Tier 1: Almost Free (No Extra Training Cost)

### 1. Test-Time Augmentation (TTA)
- At inference, run the model on original + flipped/rotated versions, average outputs.
- **Cost**: Zero training cost, ~4x inference time.
- **Gain**: +0.1–0.3 dB PSNR.

### 2. Self-Ensemble
- Average predictions from multiple checkpoints (e.g., epoch 45, 47, 49, 50).
- **Cost**: Zero additional training.
- **Gain**: +0.1–0.2 dB.

### 3. Exponential Moving Average (EMA) Weights ⭐ TOP 3
- Maintain a running average of model weights during training.
- Use the EMA model for evaluation instead of the raw model.
- **Cost**: ~5% extra memory, zero extra compute.
- **Gain**: +0.1–0.3 dB.

---

## Tier 2: Minimal Extra Cost, Big Gains

### 4. Frequency-Domain Loss (FFT Loss) ⭐ TOP 3
- Compare Fourier transforms of prediction vs ground truth.
- Bokeh is fundamentally a frequency-domain operation (blur = low-pass filter).
- **Cost**: ~5% extra per iteration.
- **Gain**: Significantly sharper transitions between in-focus and out-of-focus regions.

```python
# Conceptually:
fft_loss = L1(torch.fft.rfft2(pred), torch.fft.rfft2(target))
```

### 5. Edge-Aware / Gradient Loss
- Penalize differences in Sobel/Laplacian edges between prediction and target.
- Directly targets object boundary artifacts — the hardest part of bokeh rendering.
- **Cost**: Negligible.
- **Gain**: Cleaner bokeh-to-sharp transitions.

### 6. Aperture-Aware Data Sampling
- Oversample rare aperture values (very wide f/1.2 or very narrow f/16).
- **Cost**: Zero — just change the sampler.
- **Gain**: Better generalization across the full aperture range.

---

## Tier 3: Moderate Cost, Potentially Game-Changing

### 7. Depth-Weighted Loss ⭐ TOP 3
- Weight pixel-wise loss by inverse depth certainty.
- Spend more loss budget on tricky bokeh transition zones.
- **Cost**: ~2% extra compute.
- **Gain**: Directly targets where SOTA models fail.

```python
# Conceptually:
transition_weight = 1.0 + alpha * gradient_magnitude(depth_map)
loss = (L1_per_pixel * transition_weight).mean()
```

### 8. Contrastive Aperture Learning
- Show model pairs of the same scene at different apertures + contrastive loss.
- Dataset already supports this (same source, multiple target apertures).
- **Cost**: ~10% extra (pair construction).
- **Gain**: Much better aperture disentanglement.

### 9. Progressive Resolution Training
- Phase 1 at 256, Phase 2 at 384, Phase 3 at 512.
- **Cost**: Phase 3 is slower but with fewer epochs.
- **Gain**: +0.2–0.5 dB, better real-world performance.

### 10. Learnable Bokeh Kernel Prior
- Inject a physically-inspired disc/hexagonal blur kernel as inductive bias.
- Real lenses produce specific bokeh shapes — gives the model a strong prior.
- **Cost**: A few extra parameters, negligible.
- **Gain**: More physically realistic bokeh (important for NTIRE judges).

---

## Top 3 Recommendations (Best ROI)

| Rank | Technique             | Why                                                                 |
|------|-----------------------|---------------------------------------------------------------------|
| #1   | **FFT Loss**          | Bokeh = frequency operation. Most natural supervision signal.       |
| #2   | **Depth-Weighted Loss** | Directly targets the hardest pixels (bokeh boundaries).           |
| #3   | **EMA Weights**       | Completely free performance boost, no downside.                     |

**Expected combined gain: +0.3–0.8 dB PSNR over baseline.**
