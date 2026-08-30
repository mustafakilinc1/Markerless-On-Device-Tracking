# Third-Party Notices

The MIT license in [`LICENSE`](LICENSE) covers the original work in this
repository: the training toolchain under `RobotKeypointTraining/`, the
first-party Unity scripts, scenes and shaders under
`Unity MR Neuro Exam Project/Assets/{Scripts,Shaders,Editor,Prefabs,Scenes,ArmSimulation}/`,
the trained models under `supplemental_materials/models/`, and the
documentation.

It does **not** cover the third-party components redistributed inside the
Unity project, each of which remains under its own license:

| Component | Location | License |
| :--- | :--- | :--- |
| `org.nesnausk.gaussian-splatting` (Aras Pranckevičius) | `Unity MR Neuro Exam Project/Packages/org.nesnausk.gaussian-splatting/` | MIT — see the package's own [`LICENSE.md`](Unity%20MR%20Neuro%20Exam%20Project/Packages/org.nesnausk.gaussian-splatting/LICENSE.md) |
| Unity MR Template assets | `Assets/MRTemplateAssets/` | Unity Companion License |
| Unity XR Interaction Toolkit samples | `Assets/Samples/`, `Assets/XRI/` | Unity Companion License |
| TextMesh Pro assets | `Assets/TextMesh Pro/` | Unity Companion License |
| Meta / Oculus integration | `Assets/Oculus/`, `Assets/Plugins/` | Meta Platform Technologies SDK License |

Unity Companion License: https://unity.com/legal/licenses/unity-companion-license

## Removed Art Assets

Two sets of licensed third-party art have been **removed** from this artifact,
because their licenses permit redistribution only inside a compiled application
and not as raw source assets:

| Removed | Was at | Source |
| :--- | :--- | :--- |
| Hospital environment art pack (1 normal map) | `Assets/Hospital_Package/` | Unity Asset Store |
| 19 stock surface textures (~25 MB) | `Assets/Materials/Textures/TexturesCom_*` | textures.com |

The materials that referenced them still exist and the scenes load without
missing references — every affected texture slot was explicitly set to `None`
(`fileID: 0`) rather than left pointing at an absent GUID. The affected
materials render as untextured base colors:

- `tourniquet`, `tourniquet_Immersive` (normal map only)
- `BambooWall`, `carpet`, `CityWall`, `GridFloor`, `GridFloor 1`,
  `MarbleFloor`, `Veneer`, `WaitingWall2`, `WoodenFloor`, and their
  `GeneratedImmersive` variants

To restore the intended environment appearance, re-acquire the packages under
your own license and reassign the texture slots in those materials. None of the
removed assets are used by the tracking pipeline, the neural network, the
synthetic dataset generation scene, or any reported result — they are
environment set dressing only.
