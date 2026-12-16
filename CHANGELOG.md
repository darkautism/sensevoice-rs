# Changelog

## [Unreleased]

## [v0.2.0]

### Changed

- **rknn-rs 0.3.0** (rknn-sys-rs 0.2.0, RKNN Toolkit 2.5.0 headers). rknn-rs 0.3 makes `Rknn`
  `Send` but not `Sync`, and setting inputs, running and reading outputs now take `&mut self`.
  The RKNN context is now held in a `Mutex`, so `SenseVoiceSmall` keeps its `&self` inference API
  and stays `Send + Sync`. Calls from several threads on one instance run one at a time on the
  NPU; create one instance per thread for parallel inference. The output is decoded while the
  context is locked, so no copy of the output tensor is made.
- **hf-hub 1.0** (`blocking` feature): model downloads use `HFClientSync` instead of the removed
  `hf_hub::api::sync::Api`. Examples and the Readme are updated to match.
- Dependency updates: candle-core / candle-nn 0.11.1, regex 1.13.2, futures 0.3.34,
  tokio 1.54 (dev), and a full `cargo update` of the lockfile. This clears the open security
  advisories for zip, rustls, rustls-webpki, openssl, rand and cookie in `Cargo.lock`.
- The dependency tree now needs Rust 1.95 or newer.

- **Publish workflow**: `.github/workflows/publish.yml` publishes to crates.io from `master`
  when the version in `Cargo.toml` is not on crates.io yet, using crates.io Trusted Publishing
  (no token stored). It can also be started by hand.

### Fixed

- The `stream` example declares `required-features = ["stream"]`, so `cargo build --examples`
  works without that feature.
- Doc examples compile again, and all clippy warnings are fixed.

## [v0.1.7]

- Last release before this changelog.
