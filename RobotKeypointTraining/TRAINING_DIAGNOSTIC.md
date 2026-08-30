# Keypoint Training — Diagnostic Review

**Date:** 2026-08-08
**Scope:** `scripts/train.py`, `scripts/model.py`, `scripts/dataset.py`, and the overall synthetic → real training strategy.
**Reference run:** `training_log.txt` — 80 epochs, 10,912 s (~135 s/epoch), best PCK@5 = 82.3%.
**Target hardware:** 4× A100, the institutional HPC cluster. Deployment: Quest 3 / Unity Sentis GPUCompute.

---

## Verdict

The **pipeline shape is right** — heatmap regression, synthetic pretrain → real fine-tune, a frozen holdout as the release gate. I would not restructure it.

The problem is **where the effort is going**. Compute is being spent on the axes with the lowest return (more synthetic samples, full-resolution convolutions, training from scratch) and under-spent on the ones that actually move real-world accuracy (pretrained features, generator diversity, the 5,208 labelled real frames already on disk).

Training is also running roughly **10× slower than compute-bound**, almost entirely for mechanical reasons that are cheap to fix.

### What is already good

Worth stating, because it is better than typical:

- **The frozen real holdout in `scripts/evaluate.py` is well designed.** Seeded split, read in exactly one place, explicitly never touched by train/fine-tune, exit code as the machine-readable verdict. This is the correct instinct and most projects get it wrong.
- Config-by-env (`RKT_CONFIG`) with a `config_used.json` snapshot written next to every run.
- Provenance tracking, per-keypoint PCK at multiple thresholds, per-epoch history in `run_info.json`.

---

## Start here — before changing anything

Look at the **worst 50 predictions, broken down per keypoint**. `evaluate.py` already computes per-keypoint PCK; that table is the highest-value artefact in the repo right now.

The specific question: **is `elbow_hinge` the failing keypoint?**

- If `forearm_tip` and `forearm_mid` are ~95% and `elbow_hinge` is ~55%, the ceiling is about that one keypoint — see [Problem 2](#problem-2--the-receptive-field-is-probably-too-small) and the [auxiliary hinge head](#add-an-auxiliary-hinge-angle-head). Architecture jumps to the top of the list.
- If error is spread evenly across keypoints but concentrated on **real** images, it is a domain-gap problem and architecture barely matters.

These two findings point to opposite work. Thirty minutes of looking beats another 3-hour run. **Let the error analysis pick the next task.**

---

## Part 1 — Why training is slow

### The model is not small

782k parameters, but parameters are the wrong metric. Compute is what the GPU spends time on:

| Stage | Resolution | MACs / image |
|---|---|---|
| `enc1` (3→32, 32→32) | 192² | **372 M** |
| `enc2` (32→64, 64→64) | 96² | **510 M** |
| `enc3` (64→128, 128→128) | 48² | 510 M |
| `enc4` + `up1` + `dec1` + `head` | 24² / 48² | 570 M |
| **Total** | | **≈1.96 GMACs (3.9 GFLOPs)** |

For reference, **ResNet-18 at 224² is 1.8 GMACs**. This network costs *more* per image than ResNet-18. It is parameter-light and activation-heavy — a shape that matters below.

### But compute does not explain the runtime

84.6k train images × ~11.8 GFLOPs (fwd + bwd) ≈ **1.0 PFLOP/epoch**. Four A100s at even a mediocre 15% MFU should finish that in **~10–20 s**. Observed: **~135 s/epoch**.

**The GPUs are mostly idle.** Ranked causes:

#### 1. `nn.DataParallel` on 4 GPUs — the single biggest problem

`train.py:155-156`

DataParallel is one Python process that re-replicates the model to all 4 GPUs *every forward step*, scatters the batch, then **gathers all output activations back to GPU0** and computes the loss there. This network is the worst case for it: tiny weights (cheap to replicate) but large activations (expensive to gather). Add the GIL serialising four devices from one process. Realistic speedup is ~1.5×, not 4×.

Worse, one process means **one DataLoader feeding all four GPUs** — whatever the CPU produces is the hard ceiling for the entire node.

→ Use DDP via `torchrun --nproc_per_node=4`. Four processes, each with its own dataloader and workers, which also multiplies data throughput by 4.

#### 2. Data-loader bound, and the loader is doing expensive work

`dataset.py:107-165`

Per sample, per worker: PNG decode → PIL brightness → contrast → gamma → bilinear rotate → resize → `to_tensor` → **`gaussian_blur` (a real convolution, on CPU, 70% of samples, `dataset.py:144`)** → noise → normalise → build a 48² Gaussian per keypoint.

That is easily 5–8 ms/sample. With `NUM_WORKERS=12` on a 16-CPU allocation, the ceiling is ~1,500–2,400 img/s. Observed: 84.6k / 135 s ≈ **626 img/s**. Consistent with fully CPU bound.

Two fixes, both large:

- **Pre-decode the dataset once** into a uint8 memmap (94k × 192×192×3 = 10.4 GB, fits in `--mem`). Eliminates PNG decode entirely.
- **Move photometric augmentation to the GPU, batched.** Brightness/contrast/gamma/noise are pointwise ops — microseconds on an A100, milliseconds per-sample in PIL. `gaussian_blur` as a batched depthwise conv on GPU is essentially free. Leave only rotation and heatmap building on CPU.

#### 3. Two full validation passes per epoch

`train.py:277-278`

`compute_loss(val_loader)` and `compute_pck(val_loader)` each iterate the whole val set independently — 9.4k images decoded twice per epoch. Both need the same `pred`. Merge into one pass for a free ~10–15%.

#### 4. `.item()` inside the training loop

`train.py:273`

Two `.item()` calls per iteration force a GPU→CPU sync every step, stalling exactly the pipeline that `non_blocking=True` and `pin_memory` exist to keep full. Accumulate `loss.detach()` as a tensor; call `.item()` once at epoch end.

#### 5. `cudnn.benchmark` is never set

Input shape is fixed at 192², which is precisely when autotuning pays. One line:

```python
torch.backends.cudnn.benchmark = True
```

### Expected outcome

DDP + pre-decoded data + GPU-side augmentation should take **~135 s/epoch → ~15–25 s/epoch** (5–8×), at which point the run is actually near compute-bound. Items 3–5 are roughly 30 minutes of work for ~20% on their own.

---

## Part 2 — Approach and methodology

### 1. The 5,208 labelled real images are being treated as an afterthought

`real_captures_new/` holds **5,208 labelled real frames**. That is not "fine-tuning data" — for a 3-keypoint model on a rigid object, it is enough to train on directly. The current framing (94k synthetic is the main event, real is a fine-tune) is likely backwards.

Run three variants and let the frozen holdout decide:

- real-only
- synthetic-pretrain → real fine-tune (current)
- joint training, real oversampled ~5–10×

Synthetic may be buying much less than 94k images of effort suggests. Valuable to know either way.

### 2. Sample count is not the constraint — generator diversity is

94k images, but the generator has **58 backgrounds** (`data/backgrounds/`) and one arm asset. That is ~1,600 images per background. The underlying degrees of freedom are camera pose (6) + hinge angle (1) + lighting + background choice — roughly a 10-dimensional manifold sampled 94,000 times. Returns saturated long ago.

**Test it:** train on a 10k subset. Expect synthetic val PCK within ~1% of the 94k number. If so, that is a **9× faster iteration loop for free** — worth more than every code optimisation in Part 1 combined.

To get more from synthetic, add *diversity* (backgrounds, distractors, materials, lighting), not more *samples*.

### 3. Steer on the real holdout, not synthetic val

Synthetic train and val are i.i.d. draws from one fixed generator — camera pose is randomised per frame, so there is no near-duplicate leakage, but there is also **essentially zero distributional distance** between the two splits. Synthetic val PCK measures "how well did I fit the generator," which saturates well before real performance does. Checkpoint selection (`best.pth`, `best_pck.pth`) currently picks on that proxy.

Keep the holdout frozen — do **not** select on it, that design is correct — but print real-holdout PCK each epoch as a **read-only diagnostic**. The moment synthetic val keeps climbing while real holdout flattens, synthetic training is done and further epochs are overfitting the renderer. Right now that crossover is invisible.

### 4. Drop the hand-tuned photometric ranges

`dataset.py:110-134` — brightness 0.35–1.25 × gamma 0.7–1.8, tuned against a measured real mean of 0.22. This is manual domain matching: it works until the room lighting changes, then it silently stops working.

Grayscale input plus local contrast normalisation removes most of the brightness gap *by construction* rather than by tuning. Simpler and more robust.

Note that `pos_weight=10` and `dsnt_lambda=0.5` are partly compensating for the normalisation issue in Part 4. Fix that first; these may want retuning, or stop mattering.

### 5. Get the experiment cycle under 15 minutes

Everything above is testable in ~10 minutes per run on a 10k subset with the real holdout as the metric. Each question currently costs three hours, which is the real reason the loop feels slow. **This is worth more than any single item on this list, because it is what lets you run them.**

---

## Part 3 — Architecture

It works and it deploys. It is not the best available, and two things are specifically wrong.

### Problem 1 — it is not actually a U-Net

`model.py:60-76`:

```python
e1 = self.enc1(x)                    # 192²  — 372 MMACs
e2 = self.enc2(self.pool1(e1))       #  96²  — 510 MMACs
e3 = self.enc3(self.pool2(e2))       #  48²
e4 = self.enc4(self.pool3(e3))       #  24²
d1 = self.up1(e4)                    #  48²
d1 = torch.cat([d1, e3], dim=1)      #  ← the only skip
```

There is **one** skip connection, from `e3` (`model.py:66`). `e1` and `e2` are pure feedforward — nothing in the decoder ever sees them.

The cost structure of U-Net has been inherited without using its product. U-Net keeps an expensive full-resolution encoder path *because it outputs at full resolution and needs those skips*. This model outputs at stride 4. Those two blocks are functioning as an **882-MMAC stem — 45% of the whole network** — to produce a 64-channel map at 96². A ResNet-18 stem reaches stride 4 for ~118 MMACs.

→ **Replace `enc1`+`enc2` with a real stem** (two stride-2 3×3 convs, ~40 MMACs). Cuts ~40% of total compute and removes nothing the decoder was using.

### Problem 2 — the receptive field is probably too small

Hand calculation (conv3×3: `r += 2j`; pool2: `r += j`, then `j *= 2`):

| After | RF (px) |
|---|---|
| `enc1` | 5 |
| `enc2` | 14 |
| `enc3` | 32 |
| `enc4` (bottleneck) | 68 |
| `dec1` + `head` | **≈92** |

Effective receptive field is meaningfully smaller than the theoretical figure in practice. So each output prediction sees at most ~92 px of a 192 px image — under half the frame, realistically less.

Fine for `forearm_tip`, a local distinctive feature. **Possibly not fine for `elbow_hinge`**, an interior joint whose position depends on the global configuration of the arm. If the arm spans most of the frame, the network structurally cannot see enough context to resolve it.

This is a concrete, testable mechanism for the suspected ceiling — and it is why the per-keypoint error analysis comes first.

→ Fix pairs perfectly with Problem 1: **add a stage at 12²**. At 144 pixels depth is nearly free, and it pushes the receptive field past full-image coverage. Trade expensive high-resolution layers for cheap low-resolution depth.

### Target shape

Same family, same simplicity, rebalanced:

```
stem:   3→24  s2 (96²),  24→48 s2 (48²)     ~40 MMACs
stage:  48→64            (48²)
stage:  64→128  pool     (24²)
stage:  128→192 pool     (12²)   ← new: global context
up 12²→24²→48², skips from the 48² and 24² stages
head @48² → 3 channels
```

Roughly **350–450 MMACs** (vs ~1,960 now), full-image receptive field, expected equal or better accuracy. Channel counts are a starting point, not a spec.

### Add an auxiliary hinge-angle head

Every label carries `hinge_angle_degrees` and it is currently discarded. The three keypoints lie on a rigid kinematic chain with essentially **one** degree of freedom; predicting them as three independent heatmaps throws that away.

Add a second head off the bottleneck: global pool → 1 scalar → regress hinge angle, small loss weight. Cheap multi-task learning that pushes features toward the actual latent variable rather than three unrelated blobs. Since hinge-angle ambiguity is where the ceiling is suspected to live, this targets the problem directly. Nearly free, and easy to ablate.

### Pretrained backbone — with a deployment caveat

ImageNet-pretrained low-level features transfer across the sim-to-real gap far better than features learned exclusively on Unity renders. This is likely the largest single gain available on the real holdout.

**But choose the backbone for the target, not for FLOPs.** Depthwise-separable convolutions (MobileNetV3) look excellent on paper but are memory-bound, and on mobile GPU compute shaders — Sentis GPUCompute on the Quest 3's Adreno — they frequently underperform dense convs of comparable FLOPs. **ShuffleNetV2 or a plain-conv ResNet-18 stem is the safer bet here.** Benchmark on-device before committing.

### BatchNorm gotcha at fine-tune time

`DoubleConv` uses BN throughout. Fine-tuning on real captures with a small batch overwrites BN's running statistics with a small, non-representative sample — a very common cause of "fine-tuning made it worse." Freeze BN running stats during fine-tune (`.eval()` on the BN modules) and see whether that alone changes the result.

Given `checkpoints/fine_tuned_2026-07-07_dark-labels.pth.quarantined`, that stage has bitten before.

---

## Part 4 — Correctness issues

These are not performance items. They affect what the numbers mean.

### 1. DSNT applied over a sigmoid output

`train.py:103-119`, `model.py:54`

`soft_argmax` sum-normalises a **sigmoid** map and treats it as a distribution. It is not one. Across 2,304 pixels, even a quiet 0.02 background carries ~46 units of mass against a peak's ~10 — so the centroid is **systematically dragged toward image centre**, worst for keypoints near the edges.

→ Use a spatial softmax, or subtract a background estimate before the centroid. This is a real bias, not a nitpick.

### 2. Loss and metric compare against the target heatmap, not the labels

`train.py:120` (`dsnt_coordinate_loss`), `train.py:~200` (`compute_pck`)

Both take `soft_argmax` of the **GT heatmap** as reference, when exact label coordinates are sitting in the JSON. The bias from issue 1 therefore partially cancels inside the metric, which makes the reported PCK **self-consistently wrong** rather than merely noisy. Free to fix.

### 3. `label_w` / `label_h` are read and never used

`dataset.py:94`, `dataset.py:153`

Keypoints are scaled by `heatmap_size / input_size` (0.25) directly from original-image pixel coordinates. Correct **only** because every image happens to be 192×192. Any image at a different resolution silently gets wrong labels. A latent landmine, not a current bug.

### 4. Rotated-out keypoints are clamped, not marked invisible

`dataset.py:121`, `dataset.py:159`

After ±10° rotation, a keypoint pushed outside the frame is clamped to the border and **still gets a full-brightness Gaussian**. The model is being trained to hallucinate keypoints at image edges. Mark them `visible=False` instead — the zero-heatmap path already exists.

---

## Recommended order of work

| # | Task | Cost | Why it is here |
|---|---|---|---|
| 1 | Per-keypoint error analysis on the worst 50 | 30 min | Decides everything below |
| 2 | 10k-subset run; confirm val PCK holds | 1 run | Buys the fast iteration loop |
| 3 | Single val pass, drop `.item()` sync, `cudnn.benchmark` | 30 min | Low risk, no restructuring, ~20% |
| 4 | Fix DSNT normalisation + compare against real labels | 1 h | Makes the numbers mean what you think |
| 5 | Real-data ablation (real-only / fine-tune / joint) | 3 runs | Answers what synthetic is worth |
| 6 | DDP + pre-decoded memmap + GPU augmentation | ~1 day | The 5–8× speedup |
| 7 | Architecture rebalance + aux hinge head | ~1 day | Promote to top if `elbow_hinge` is the failure |
| 8 | Pretrained backbone, benchmarked on-device | ~1 day | Largest expected real-holdout gain |

Items 1 and 2 are nearly free and will likely reframe the rest. **Do not start at 7 or 8** — they are the most interesting items, which is exactly the risk.

---

## Appendix — how these numbers were derived

| Figure | Source | Confidence |
|---|---|---|
| ~135 s/epoch | `training_log.txt`, 10,912 s / 80 epochs | Measured |
| 626 img/s | 84,594 train imgs / 135 s | Measured |
| 93,993 synthetic images, 192×192 | `ls data/images`, PNG IHDR = `0x000000c0` | Measured |
| 58 backgrounds | `ls data/backgrounds` | Measured |
| 5,208 real labels / 5,238 images | `ls real_captures_new/` | Measured |
| 3 keypoints (`forearm_tip`, `forearm_mid`, `elbow_hinge`) | label JSON | Measured |
| 1.96 GMACs/image | Hand-computed per layer; matches the 782k param count reported by `train.py` | Hand calculation |
| RF ≈ 92 px | Hand-computed layer by layer | Hand calculation, unverified in code |
| ~10–20 s/epoch compute-bound | 1.0 PFLOP/epoch ÷ 4× A100 at 15% MFU | Estimate, order-of-magnitude only |
| 350–450 MMACs for the proposed net | Hand-computed from the sketch above | Rough estimate |

The two hand calculations (MACs, receptive field) are worth confirming with `fvcore` or `torchinfo` before acting on the architecture items — they drive Part 3's conclusions.
