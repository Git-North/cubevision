# Packaging

How cubevision is installed through package managers. `flake.nix` has to sit at the repository root; the package it
builds is `packaging/nix/package.nix`.

| System | Package | Status |
|---|---|---|
| Linux, macOS | Nix flake (`flake.nix`, `nix/package.nix`), built from source | written; built and checked on macOS |
| macOS (and Linuxbrew) | Homebrew formula, in the user's tap `Git-North/homebrew-lavabo` (not in this repo) | `brew install --HEAD git-north/lavabo/cubevision` until the first tag; written by the tap session |
| Windows | Scoop manifest, in the universal bucket (`Git-North/homebrew-lavabo`, `bucket/`), not in this repo | draft validated against Scoop's schema; the zip comes from `release.yml` (not run yet) |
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
`CUBE_MODELS` to the user's data folder, the one the app also chooses by itself since it no longer looks beside its
executable alone. The dev shell sets the same variables, for `cargo run`. Tests are off in the package (they take minutes);
the CI runs them. `x86_64-darwin` is left out: nixpkgs-unstable no longer supports it.

Without `CUBE_MODELS` the app uses the same folder (`fetch::folder`): `models` beside the program only when
it is there or the program came with its own `runtime` folder, as the Windows zip does.

## Licences

The program holds four works of others whose notices go with every package: the algorithms of
`crates/cube-teach/data/algorithms.txt`, most of them from `@moishy/algsets` (MIT), the typeface Rubik (OFL), and what
the saved solves are kept and repaired with, Stoolap (Apache-2.0) and reed-solomon-simd (MIT and BSD-3-Clause; both in
`crates/cube-solves/licenses`). The algorithms' notice is compiled in and shown on the learning screen, the last two on the
screen of the saved solves. The Windows zip has all four in `licenses/`, the Nix package in `share/licenses/cubevision`.
The Homebrew formula should install the same files beside `LICENSE` (`pkgshare` or `prefix.install`): not done yet for the
last two, it is in the tap.

## Scoop and the release workflow

The manifest (`cubevision-scoop.json`, kept in the session notes folder and added to the bucket by the tap's session)
has `"depends": ["extras/gstreamer", "extras/vcredist2022"]` (Extras' GStreamer is the official installer; it sets
`GST_PLUGIN_PATH` and adds `bin` to the path, which is how the app finds GStreamer's DLLs), `"persist": "models"` (the
app looks for the models beside the executable) and `checkver` / `autoupdate` on this repository's releases
(`.../releases/download/v$version/cubevision-windows-x64.zip`, hash from the `.sha256` beside it). It carries version
`0.0.0` and a zero hash on purpose: it should go into the bucket only after the first release, with `checkver -u`.
Validated against Scoop's JSON schema; not installed (no Windows machine here).

Scoop has no ONNX Runtime package, so the zip carries it, as the current Windows release does: `runtime/directml`
(PyPI `onnxruntime-directml` 1.24.4) and `runtime/openvino` (`onnxruntime-openvino` 1.24.1 with `openvino` 2025.4.1,
their DLLs together), the layout `settings.rs` expects.

`.github/workflows/release.yml`:
- on a pushed `v*` tag it builds that zip (and its `.sha256`) on Windows and drafts a GitHub release with them;
- **on a `workflow_dispatch` it builds the zip only and keeps it as a run artifact**, a dry run without a tag;
- when the release is published it sets the formula's tag and sha256 in the tap with the tap's `bin/update-cask`,
  with a token from the tap's GitHub App (variable `TAP_APP_CLIENT_ID`, secret `TAP_APP_PRIVATE_KEY`, to be added to this repository by the user), only for the newest release, and warns and skips otherwise.

It never creates a tag. Linted with `actionlint`; **not run**, so the ONNX Runtime wheels' DLL layout and the zip are
untested. It builds the app, so it needs the GStreamer media PR to have landed before a real release.

## Not tested

Installing on Linux; the Nix package's window; a camera or a video through an installed package; the Nix build since
ffmpeg was taken out of it.
