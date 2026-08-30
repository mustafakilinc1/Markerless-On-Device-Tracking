# Vendored: UnityGaussianSplatting

This package was previously consumed from `file:d:/Unity/UnityGaussianSplatting/package`
via `Packages/manifest.json`. It is now an **embedded package** living inside this
repository, so the 3DGS renderer is versioned together with the project and can be
modified directly.

## Provenance

- Upstream: https://github.com/aras-p/UnityGaussianSplatting
- Upstream commit at vendor time: see `UPSTREAM_COMMIT.txt`
  (`2c6fed37da67a217367261fcfcd3316d34c73e76`)
- Vendored on: 2026-08-14
- The local (uncommitted) modifications that existed in the external checkout at
  vendor time are captured in `LOCAL_PATCHES_AT_VENDOR_TIME.patch` for reference.
  Those changes are **already applied** to the files here.

## Local divergence from upstream (carried over)

These were made for this project and are not upstream:

| Area | Change |
| --- | --- |
| `Shaders/GaussianComposite.shader` | Rewritten for URP `Blitter`; explicit `SRGBToLinear` on the un-premultiplied colour |
| `Shaders/SplatUtilities.compute` | Per-eye VP/P matrices (`_UseEyeMatrices`, `_ViewDataOffset`) for XR single-pass; linear-blend-skinning (`_BoneMatrixA/B`, `_SplatWeights`) |
| `Shaders/RenderGaussianSplats.shader` | `_ViewDataOffset` indexing for the doubled stereo view-data buffer |
| `Shaders/GaussianSplatting.hlsl` | `FlipProjectionIfBackbuffer` excluded from compute stage |
| `Shaders/SortCommon.hlsl`, `DeviceRadixSort.hlsl`, `Runtime/GpuSorting.cs` | `[unroll]` disabled and 256-thread init dispatch — workarounds for the sort on this hardware |
| `Runtime/GaussianSplatRenderer.cs`, `GaussianSplatURPFeature.cs`, `GaussianSplatHDRPPass.cs` | URP renderer-feature integration + stereo/skinning plumbing |

## Note on `Packages/manifest.json`

The `org.nesnausk.gaussian-splatting` entry was **removed** from `manifest.json`.
Embedded packages (any folder under `Packages/` with a `package.json`) are discovered
automatically; leaving a `file:` entry pointing at the old external path would conflict.
