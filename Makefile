CARGO ?= cargo

.PHONY: check fmt fmt-check clippy test nextest gate

check:
	$(CARGO) check --all-targets --all-features

fmt:
	$(CARGO) fmt --all

fmt-check:
	$(CARGO) fmt --all -- --check

clippy:
	$(CARGO) clippy --all-targets --all-features -- -D warnings

test:
	$(CARGO) test --all-features

nextest:
	$(CARGO) nextest run --workspace --all-features --profile ci

gate: fmt-check nextest clippy
