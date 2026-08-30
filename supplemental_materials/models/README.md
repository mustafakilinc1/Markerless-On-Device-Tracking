# Deployable ONNX Models & Provenance Manifests

This directory contains standalone ONNX models optimized for on-device inference (Meta Quest 3 via Unity Sentis) and cryptographic provenance receipts.

## Model Index

| Model File | Size | Architecture / Task | Provenance Manifest | Verified PCK@5 |
| :--- | :--- | :--- | :--- | :--- |
| **`ft_model.onnx`** | 3.15 MB | Fine-tuned `KeypointHeatmapNet` U-Net keypoint estimator (3 keypoints + angle head) | [`ft_model_provenance.json`](ft_model_provenance.json) | **91.94%** (Real Holdout) |
| **`rawftmodel.onnx`** | 3.16 MB | Export with raw heatmap and explicit sub-pixel keypoint denormalization | [`rawftmodel_provenance.json`](rawftmodel_provenance.json) | **91.94%** (Real Holdout) |

## Model Inputs and Outputs

- **Input Tensor**: `input` shape `(1, 3, 192, 192)`, normalized RGB image.
- **Output Tensors**:
  - `heatmaps`: `(1, 3, 48, 48)` confidence maps for base, elbow, and wrist.
  - `angle_degrees`: `(1, 1)` estimated joint angle in degrees.
  - `keypoints_norm`: `(1, 3, 2)` normalized 2D sub-pixel coordinates in `[-1.0, 1.0]`.

## Cryptographic Provenance

Every model is paired with a JSON manifest specifying:
- Exact training run ID (`ft_012`)
- Source PyTorch checkpoint SHA256
- Exported ONNX SHA256
- Evaluation metrics on the frozen Quest 3 real-world holdout dataset
