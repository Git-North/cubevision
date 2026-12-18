# Packaging

How cubevision is installed through package managers. `flake.nix` has to sit at the repository root; the package it
builds is `packaging/nix/package.nix`.

| System | Package | Status |
|---|---|---|
| Linux, macOS | Nix flake (`flake.nix`, `nix/package.nix`), built from source | written; built and checked on macOS |
| macOS (and Linuxbrew) | Homebrew formula, in the user's tap `Git-North/homebrew-lavabo` (not in this repo) | `brew install --HEAD git-north/lavabo/cubevision` until the first tag; written by the tap session |
| Windows | Scoop bucket | postponed by the user, 2026-12-18 |
| Windows | winget `gstreamerproject.gstreamer` | the in-app fallback in `needs.rs`: the media session's job |

```sh
nix run github:Git-North/cubevision
nix develop            # a shell with GStreamer and ONNX Runtime for `cargo run`
```

## Dependencies

- **GStreamer**: nixpkgs `gst_all_1` base, good, bad and libav. (Homebrew's `gstreamer` bundles every set; on this
  Mac it has `avfvideosrc` for cameras, `vtdec_hw` for hardware H.264/HEVC and `avdec_h265` from libav.)
- **ONNX Runtime**: the app loads it at run time (`ort` with `load-dynamic`), so the Nix package wraps the program
  with `ORT_DYLIB_PATH` (`--set-default`: a library the user names wins). nixpkgs' build has CoreML on macOS
  (`onnxruntime_USE_COREML`), Homebrew's too (checked in the bottle). Neither has OpenVINO, MIGraphX or, by default,
  CUDA: an accelerated runtime needs `ORT_DYLIB_PATH`.
- The `ort` crate asks for ONNX Runtime 1.24; nixpkgs has 1.27 and Homebrew 1.32. Whether `ort` accepts those is
  **not tested** (the spike in `spikes/` ran 1.31 on Linux).

## Nix

The package wraps the program with `ORT_DYLIB_PATH`, `GST_PLUGIN_SYSTEM_PATH_1_0` (base, good, bad, libav), and on
Linux `LD_LIBRARY_PATH` for the libraries winit and wgpu open by name (Vulkan, GL, Wayland, X11). It also sets
`CUBE_MODELS` to the user's data folder: the app's default is beside its executable, which is read-only in the
store. The dev shell sets the same variables, for `cargo run`. Tests are off in the package (minutes, need ffmpeg);
the CI runs them. `x86_64-darwin` is left out: nixpkgs-unstable no longer supports it.

Open, for the app rather than the packages: the window's own "download the models" button was not checked against
`CUBE_MODELS`; the real fix is the models' default folder coming from `dirs`, as the platform-agnostic rule says.

## Scoop, if it comes back

Manifest with `"depends": ["extras/gstreamer"]` (Extras has it; official installer, sets `GST_PLUGIN_PATH`, adds
`bin` to the path) and probably `extras/vcredist2022`. Scoop has no ONNX Runtime package, so the release zip carries
it, as the current Windows release does: `runtime/directml` (PyPI `onnxruntime-directml` 1.24.4) and
`runtime/openvino` (`onnxruntime-openvino` 1.24.1 with `openvino` 2025.4.1, their DLLs together), the layout
`settings.rs` expects. `"persist": "models"` keeps the models across upgrades. A release workflow on `v*` tags would
build that zip as a draft release.

## Not tested

Installing on Linux; the Nix package's window; a camera or a video through an installed package (the app still reads
with ffmpeg and nokhwa until the GStreamer media PR lands, so GStreamer is declared but not yet used).
