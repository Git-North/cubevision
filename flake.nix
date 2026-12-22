# What: the Nix flake of cubevision: the package, an app to `nix run`, and a dev shell with GStreamer and ONNX Runtime.
# Why: Nix is one of the three ways to install it (with Homebrew and Scoop, see packaging/); the package itself is
# in packaging/nix/package.nix so nixpkgs could take it unchanged. [Claude Sonnet 5.5, 2026-12-18]
{
  description = "cubevision: reads a Rubik's Cube from a camera or a video";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs =
    { self, nixpkgs }:
    let
      # x86_64-darwin is left out: nixpkgs-unstable no longer supports it (its last release is 26.05).
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forAll = f: nixpkgs.lib.genAttrs systems (system: f system nixpkgs.legacyPackages.${system});
    in
    {
      packages = forAll (
        _: pkgs: rec {
          cubevision = pkgs.callPackage ./packaging/nix/package.nix { };
          default = cubevision;
        }
      );

      apps = forAll (
        system: _: {
          default = {
            type = "app";
            program = "${self.packages.${system}.cubevision}/bin/cubevision";
          };
        }
      );

      # What: a shell to build in. ORT_DYLIB_PATH and GST_PLUGIN_SYSTEM_PATH_1_0 are what the wrapper sets for the
      # package; LD_LIBRARY_PATH is for the window's libraries on Linux. Why: `cargo run` has no wrapper.
      # [Claude Sonnet 5.5, 2026-12-18]
      devShells = forAll (
        _: pkgs:
        let
          gst = pkgs.gst_all_1;
          plugins = [
            gst.gstreamer
            gst.gst-plugins-base
            gst.gst-plugins-good
            gst.gst-plugins-bad
            gst.gst-libav
          ];
        in
        {
          default = pkgs.mkShell {
            packages = [
              pkgs.cargo
              pkgs.rustc
              pkgs.clippy
              pkgs.rustfmt
              pkgs.pkg-config
              # ffmpeg/ffprobe: read by name on this base; remove with the GStreamer port. [Claude Sonnet 5.5, 2026-12-22]
              pkgs.ffmpeg
            ] ++ plugins;
            ORT_DYLIB_PATH = "${pkgs.lib.getLib pkgs.onnxruntime}/lib/libonnxruntime${pkgs.stdenv.hostPlatform.extensions.sharedLibrary}";
            GST_PLUGIN_SYSTEM_PATH_1_0 = pkgs.lib.makeSearchPathOutput "lib" "lib/gstreamer-1.0" plugins;
            LD_LIBRARY_PATH = pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isLinux (
              pkgs.lib.makeLibraryPath [
                pkgs.vulkan-loader
                pkgs.libGL
                pkgs.libxkbcommon
                pkgs.wayland
                pkgs.libx11
                pkgs.libxcursor
                pkgs.libxi
                pkgs.libxrandr
              ]
            );
          };
        }
      );

      formatter = forAll (_: pkgs: pkgs.nixfmt);
    };
}
