# AGENTS.md

This repository is **naberius**: a Rust ASR service for GigaAM v4 RNNT.

Read `README.md`, `RUST_GUIDELINES.md`, and `docs/` before changing anything.

## Invariants

- **No `unsafe`.** Denied crate-wide.
- **No `.unwrap()` / `.expect()` on a runtime path.** Return typed errors; `expect()` only for
  an invariant that cannot fail, with a message naming it.
- **No silent degradation.** A path that cannot do what it claims fails closed with an error
  naming the reason.
- **Never weaken a test to make it pass.** Delete incidental assertions; do not re-pin them.
- **Annotate cancel safety** on every async fn that can be a `select!` arm.
- **Warm the streaming graph at service start.** The first live session must not pay the
  MIOpen kernel compilation.

## Toolchain

`nix develop .` provides cargo, rustc, clippy, rustfmt, nextest, sccache and typos.
The CI pins Rust 1.97.1.

## Recipes

| Task | Command |
| --- | --- |
| Type check | `cargo check --all-targets --all-features` |
| Tests | `cargo nextest run --workspace --all-features` |
| Lints | `cargo clippy --all-targets --all-features -- -D warnings` |
| Format | `cargo fmt --all` |
| Pre-commit gate | `make gate` |
