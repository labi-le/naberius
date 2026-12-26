{
  description = "naberius dev shell";

  inputs.nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          cargo
          clippy
          rustc
          rustfmt
          cargo-nextest
          sccache
          typos
        ];
        CARGO_INCREMENTAL = "0";
        RUST_BACKTRACE = "1";
        RUSTC_WRAPPER = "${pkgs.sccache}/bin/sccache";
      };
    };
}
