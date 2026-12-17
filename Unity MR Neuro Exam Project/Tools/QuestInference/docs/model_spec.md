# Model spec: ft_016_epoch1 forearm keypoint CNN (batch = 1, executable)

Source: `Assets/Training/ft_016_epoch1/model.onnx` (opset 17, 117 nodes after Constants; 35 initializers; sha256[:16] `08fd5c106023dfbe`).
Executable reference: `tools/head_numpy.py` (head, verified vs ORT to <=7e-5 deg) ; ORT intermediates in `data/tests/ref/`.
Weight names below are the short aliases used in `data/weights.json` (ONNX names in the mapping table at the end).

## 1. I/O
| tensor | shape | notes |
|---|---|---|
| `image` | [1,3,192,192] f32 | RGB, `(sRGB/255 - 0.45)/0.22` per channel (see HANDOUT_model.md) |
| `view` | [1,8] f32 | `[ray_base(3), up_base(3), crop_w/fx, valid]`; all-zero when pose unknown |
| `heatmaps` | [1,3,48,48] | `sigmoid(logits)` |
| `angle_degrees` | [1,1] | |
| `keypoints_norm` | [1,3,2] | (x,y) in [-1,1], order: tip, mid, hinge (indices 0,1,2) |
| `presence` | [1,3] | sigmoid |
| `angle_sigma_degrees` | [1,1] | |

All tensors NCHW fp32, no padding other than the conv pads. Every 3x3 conv: stride 1, pad 1, dilation 1, group 1, bias, followed by ReLU. MaxPool: k2 s2 pad 0 (floor, ceil_mode 0).

## 2. Backbone (U-Net-like, 1 skip)
Skip tensor = **`e3b`** (post-ReLU output of c6, 128ch @48x48, taken BEFORE pool3). It is concatenated as `Concat(axis=1)[up, e3b]` = 64 + 128 = **192ch** (order: ConvTranspose output FIRST, skip second).
`up` = ConvTranspose k2 s2 pad0, weight `up.w` [Cin=128,Cout=64,2,2], bias `up.b`, NO ReLU after it:
`out[co, 2y+dy, 2x+dx] = b[co] + sum_ci in[ci,y,x] * w[ci,co,dy,dx]` (non-overlapping, so it is a 1x1 GEMM with 4 output phases).
Last conv c12 (1x1, 32->3, `c12.w` [3,32,1,1], `c12.b`) has NO ReLU; its output is `logits`.
Pre-ReLU conv outputs are not needed downstream except `logits`, `up`; fuse Conv+ReLU.

MACs summed: see table. Bytes in MB (fp32 / fp16). "in" for c-layers counts only the activation read once (no re-read amplification).

| id | op | channels @spatial | tensors | MMAC | params | in MB f32/f16 | out MB f32/f16 | weight MB f32/f16 |
|---|---|---|---|---|---|---|---|---|
| c1 | Conv3x3+ReLU | 3->32 @192->192 | `image` -> `e1a` | 31.9 | 896 | 0.44 / 0.22 | 4.72 / 2.36 | 0.004 / 0.002 |
| c2 | Conv3x3+ReLU | 32->32 @192->192 | `e1a` -> `e1b` | 339.7 | 9248 | 4.72 / 2.36 | 4.72 / 2.36 | 0.037 / 0.018 |
| p1 | MaxPool2x2 | 32->32 @192->96 | `e1b` -> `pool1` | 0.0 | 0 | 4.72 / 2.36 | 1.18 / 0.59 | 0.000 / 0.000 |
| c3 | Conv3x3+ReLU | 32->64 @96->96 | `pool1` -> `e2a` | 169.9 | 18496 | 1.18 / 0.59 | 2.36 / 1.18 | 0.074 / 0.037 |
| c4 | Conv3x3+ReLU | 64->64 @96->96 | `e2a` -> `e2b` | 339.7 | 36928 | 2.36 / 1.18 | 2.36 / 1.18 | 0.148 / 0.074 |
| p2 | MaxPool2x2 | 64->64 @96->48 | `e2b` -> `pool2` | 0.0 | 0 | 2.36 / 1.18 | 0.59 / 0.29 | 0.000 / 0.000 |
| c5 | Conv3x3+ReLU | 64->128 @48->48 | `pool2` -> `e3a` | 169.9 | 73856 | 0.59 / 0.29 | 1.18 / 0.59 | 0.295 / 0.148 |
| c6 | Conv3x3+ReLU | 128->128 @48->48 | `e3a` -> `e3b` | 339.7 | 147584 | 1.18 / 0.59 | 1.18 / 0.59 | 0.590 / 0.295 |
| p3 | MaxPool2x2 | 128->128 @48->24 | `e3b` -> `pool3` | 0.0 | 0 | 1.18 / 0.59 | 0.29 / 0.15 | 0.000 / 0.000 |
| c7 | Conv3x3+ReLU | 128->128 @24->24 | `pool3` -> `e4a` | 84.9 | 147584 | 0.29 / 0.15 | 0.29 / 0.15 | 0.590 / 0.295 |
| c8 | Conv3x3+ReLU | 128->128 @24->24 | `e4a` -> `e4b` | 84.9 | 147584 | 0.29 / 0.15 | 0.29 / 0.15 | 0.590 / 0.295 |
| up | ConvTranspose2x2 s2 | 128->64 @24->48 | `e4b` -> `up` | 18.9 | 32832 | 0.29 / 0.15 | 0.59 / 0.29 | 0.131 / 0.066 |
| cat | Concat(up,e3b) | 64->192 @48->48 | `up + e3b` -> `cat` | 0.0 | 0 | 1.77 / 0.88 | 1.77 / 0.88 | 0.000 / 0.000 |
| c9 | Conv3x3+ReLU | 192->64 @48->48 | `cat` -> `d1a` | 254.8 | 110656 | 1.77 / 0.88 | 0.59 / 0.29 | 0.443 / 0.221 |
| c10 | Conv3x3+ReLU | 64->64 @48->48 | `d1a` -> `d1b` | 84.9 | 36928 | 0.59 / 0.29 | 0.59 / 0.29 | 0.148 / 0.074 |
| c11 | Conv3x3+ReLU | 64->32 @48->48 | `d1b` -> `hd0` | 42.5 | 18464 | 0.59 / 0.29 | 0.29 / 0.15 | 0.074 / 0.037 |
| c12 | Conv1x1 (logits) | 32->3 @48->48 | `hd0` -> `logits` | 0.2 | 99 | 0.29 / 0.15 | 0.03 / 0.01 | 0.000 / 0.000 |
| **total** | | | | **1962.0** | **781155** | | | 3.12 / 1.56 |

Head parameters (Gemm + beta): 6287. Total model params ~ 787442 (787k reported).
Total backbone = 1.962 GMAC = 3.924 GFLOP.

## 3. Head (exact math, batch=1)
Inputs: `logits` L [3,48,48] (c12 out), `e4b` [128,24,24] (c8 post-ReLU; the 24x24 bottleneck), `view` v [8].
Constants (all in weights.json `constants`; verified from the graph):
- `beta = exp(decode_log_beta) = 2.784063` (decode_log_beta = 1.0239115)
- `kp_grid` [48,48,2], `kp_grid[y][x] = (xs[x], xs[y])`, `xs = linspace(-1,1,48)` (step 2/47) -> reshaped [2304,2], index k = y*48 + x
- angle scale 180.0; sigma: `a=4.787491798400879`, `b=-5.886104106103516`, sigma scale 180.0; clip min 1e-6.

1. `heatmaps = sigmoid(L)` (output; not used by the rest of the head).
2. Soft-argmax decode: `z = reshape(L * beta, [3,2304])`, `p = softmax(z, axis=-1)`, `kp = p @ kp_grid` -> [3,2] = `keypoints_norm`. (Softmax on LOGITS, not on sigmoid heatmaps.)
3. Presence: `pin = concat[ mean_{y,x}(e4b) (128), max_{y,x}(e4b) (128), max_{y,x}(L) (3) ]` = 259 ; `presence = sigmoid(pres.w[3,259] @ pin + pres.b)`.
4. Angle features: `a = kp[0]-kp[1]`, `b = kp[2]-kp[1]` (each [2]); `na=||a||2`, `nb=||b||2`; `cos = sum(a*b) / max(na*nb, 1e-6)`.
   `f = concat[a(2), b(2), na, nb, cos, presence(3), view(8)]` = 18 (note: presence is the sigmoid output).
5. MLP: `h0 = relu(a0.w[64,18] f + a0.b)`; `h1 = relu(a1.w[64,64] h0 + a1.b)`; `o = a2.w[2,64] h1 + a2.b`.
6. `angle_degrees = tanh(o[0]) * 180` ; `angle_sigma_degrees = exp( sigmoid(o[1]) * 4.787491798 + (-5.886104106) ) * 180`.

Note ReduceL2 has no epsilon (zero vector -> norm 0; only the clip guards the division). `angle_detach=true` is training-only (no effect at inference).
In ONNX, the second slice for sigma uses Slice[1:2] of `ang_out` and the first Slice[0:1] -> Tanh. Output shape [1,1].

## 4. Shape/Gather/Unsqueeze/Concat chains constant at batch=1 (fold at build time)
- `/Shape,/Gather*,/Mul_1,/Unsqueeze*,/Concat_1,/Concat_2,/Reshape,/Reshape_1`: derive N=1, C=3, H=48, W=48 -> `Reshape([1,3,2304])` and `kp_grid` -> `[2304,2]`. Entirely constant.
- `/Exp (decode_log_beta)` constant -> beta. `/Constant_*`, `/Slice` index constants, `/Unsqueeze_4,5,6` (-> [1,1] reshapes for concat), all `Constant` nodes: trivial.
- `Gather_4/5/6/7 + Sub/Sub_1`: select keypoints 0,1,2 -> a, b above.
Nothing in the graph is dynamic at N=1. Only 3 true compute stages: backbone, soft-argmax/presence reductions, tiny MLP (~6k MAC).

## 5. Fusion plan hints
Conv+ReLU everywhere (conv12 no ReLU, up no ReLU); fuse the Concat by having `up` write into channels [0,64) of a 192ch buffer and c6 (or its pool) write channels [64,192) -- or read from two buffers in c9. MaxPool can be fused into c2/c4/c6 epilogues but e1b/e2b/e3b (full-res) are still needed for the skip (only e3b). c12 + sigmoid + softmax decode + presence max can be one reduction kernel.
Activation ranges (fp16 safety): see `results/activation_stats.json`; max |activation| over all cases 19.2 (logits), all else <= 15 pre-ReLU. fp16 is safe for activations; accumulate in fp32 if possible.

## 6. ONNX initializer -> alias map
conv weights: `onnx::Conv_223/224`=c1, `226/227`=c2, `229/230`=c3, `232/233`=c4, `235/236`=c5, `238/239`=c6, `241/242`=c7, `244/245`=c8, `247/248`=c9, `250/251`=c10, `253/254`=c11 (w/b).
`inner.up1.*`=up, `inner.head.3.*`=c12, `inner.presence_head.*`=pres, `inner.angle_head.{0,2,4}.*`=a0,a1,a2, `inner.decode_log_beta`. Layout stays ONNX (OIHW; Gemm [out,in]).
