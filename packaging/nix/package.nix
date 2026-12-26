# What: the Nix package of cubevision, called by ../../flake.nix (and usable from nixpkgs as it is).
# Why: ONNX Runtime and GStreamer's plugins are found at run time (`ort` with `load-dynamic`; GStreamer scans its
# plugin folders), so the program is wrapped with their paths instead of relying on the user's environment.
# [Claude Sonnet 5.5, 2026-12-18]
{
  lib,
  stdenv,
  rustPlatform,
  pkg-config,
  makeWrapper,
  gst_all_1,
  onnxruntime,
  vulkan-loader,
  libGL,
  libxkbcommon,
  wayland,
  libx11,
  libxcursor,
  libxi,
  libxrandr,
}:

let
  # What: the plugin sets the app reads with: base (convert, appsink), good (v4l2src), bad (avfvideosrc and the
  # hardware decoders on macOS), libav (H.264 and HEVC in software). Why: these are the sets the plan names;
  # ugly is left out, nothing the app opens needs it. [Claude Sonnet 5.5, 2026-12-18]
  gstPlugins = with gst_all_1; [
    gstreamer
    gst-plugins-base
    gst-plugins-good
    gst-plugins-bad
    gst-libav
  ];
  # What: the libraries the window opens by name when it starts. Why: winit and wgpu load them with dlopen, so
  # nothing links them and Nix would not put them on the path by itself; macOS has none of them.
  # [Claude Sonnet 5.5, 2026-12-18]
  windowLibs = lib.optionals stdenv.hostPlatform.isLinux [
    vulkan-loader
    libGL
    libxkbcommon
    wayland
    libx11
    libxcursor
    libxi
    libxrandr
  ];
  ortLibrary = "${lib.getLib onnxruntime}/lib/libonnxruntime${stdenv.hostPlatform.extensions.sharedLibrary}";
in
rustPlatform.buildRustPackage {
  pname = "cubevision";
  version = "0.5.0";

  # Only what the build reads, so a change under packaging/ does not rebuild it.
  src = lib.fileset.toSource {
    root = ../..;
    fileset = lib.fileset.unions [
      ../../Cargo.toml
      ../../Cargo.lock
      ../../LICENSE
      ../../crates
    ];
  };
  cargoLock.lockFile = ../../Cargo.lock;
  cargoBuildFlags = [ "-p" "cubevision" ];
  # Linked as one: half the size of a plain release build (see Cargo.toml). [Claude Opus 5.6, 2026-12-26]
  buildType = "dist";

  # The tests take minutes and need files the build does not have; CI runs them on every change.
  doCheck = false;

  nativeBuildInputs = [
    pkg-config
    makeWrapper
  ];
  buildInputs = gstPlugins;

  # What: wraps the program with ONNX Runtime's library, the plugin folders and the window's libraries.
  # `--set-default` leaves a library the user names (an accelerated build) in charge. CUBE_MODELS is the user's
  # data folder: the store is read-only, and the app's own default is beside its executable.
  # [Claude Sonnet 5.5, 2026-12-18]
  postInstall =
    let
      dataHome =
        if stdenv.hostPlatform.isDarwin then
          "$HOME/Library/Application Support"
        else
          "\${XDG_DATA_HOME:-$HOME/.local/share}";
      wrapArgs = [
        "--set-default ORT_DYLIB_PATH ${ortLibrary}"
        "--prefix GST_PLUGIN_SYSTEM_PATH_1_0 : ${lib.makeSearchPathOutput "lib" "lib/gstreamer-1.0" gstPlugins}"
      ]
      ++ lib.optional stdenv.hostPlatform.isLinux "--prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath windowLibs}"
      ++ [ "--run 'export CUBE_MODELS=\"\${CUBE_MODELS:-${dataHome}/cubevision/models}\"'" ];
    in
    # The notices of what the program holds of others: the algorithms (MIT), the typeface (OFL), and what the saved solves are
    # kept and repaired with (Apache-2.0; MIT and BSD-3-Clause). [Claude Opus 5.6, 2026-12-25]
    ''
      install -Dm644 -t $out/share/licenses/cubevision \
        LICENSE crates/cube-teach/data/LICENSE-algsets.txt crates/cubevision/assets/fonts/OFL.txt \
        crates/cube-solves/licenses/*.txt
      wrapProgram $out/bin/cubevision ${lib.concatStringsSep " " wrapArgs}
    '';

  meta = {
    description = "Reads a Rubik's Cube from a camera or a video: the moves turned, live or as a reconstruction";
    homepage = "https://github.com/Git-North/cubevision";
    license = with lib.licenses; [ asl20 mit ofl bsd3 ];
    mainProgram = "cubevision";
    platforms = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" ];
  };
}
