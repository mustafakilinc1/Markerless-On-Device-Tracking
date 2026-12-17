# Deployable ONNX Models and Provenance

The four models used by the December 2026 system. Each is byte-identical to the copy the Unity app loads from `Assets/Resources/ExperimentModels/`, and its SHA-256 prefix matches `onnx_sha256` in the manifest beside it.

| File | Role | Parameters | GMAC | Angle MAE, frozen real test (n = 290) | ONNX SHA-256 prefix |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `ft_016.onnx` | Arm teacher, the default model | 787k | 1.96 | 5.68° | `08fd5c106023dfbe` |
| `ft_017.onnx` | Arm student s050 | 299k | 0.53 | 5.20° (a) | `b9e25edf82cca72e` |
| `ft_018.onnx` | Arm student s025 | 151k | 0.28 | 6.74° (a) | `0941939a31064f7d` |
| `synth_019.onnx` | Leg model, synthetic training only | 788k | - | no real leg data | `a7243ebf6bf44890` |

(a) From an offline analysis whose output file is not included in this artifact.

## Inputs and outputs

| Tensor | Shape | Content |
| :--- | :--- | :--- |
| `image` (input) | (1, 3, 192, 192) | RGB crop, normalised as (x - 0.45) / 0.22 |
| `view` (input) | (1, 8) | Crop-centre ray (3) and camera up vector (3) in the limb-base frame, crop angular size, valid flag |
| `heatmaps` | (1, 3, 48, 48) | Keypoint maps: tip, mid, joint |
| `keypoints_norm` | (1, 3, 2) | Sub-pixel keypoints in [-1, 1] |
| `presence` | (1, 3) | Probability that each keypoint lies inside the crop |
| `angle_degrees` | (1, 1) | Joint angle in degrees |
| `angle_sigma_degrees` | (1, 1) | Learned 1-sigma uncertainty of the angle |

On the headset the models run on qinfer, the project's Vulkan engine (`Tools/QuestInference/engine/` in the Unity project). Unity Sentis is the fallback.
