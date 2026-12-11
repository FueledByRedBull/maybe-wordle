# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-11

### Added

- Unified editorial desktop GUI theme (`DESIGN.md`) with a dark navigation header, light newsprint workspace, interactive 5x6 Wordle board with clickable active-row tiles, one-click `Use guess` / `Use` move actions, progressive disclosure for move details, surviving candidates, and finite search controls, plus automated WCAG 2.2 AA contrast checks.
- Opt-in `[fallback_tier]` configuration for two-tier unlisted fallback weighting (with optional post-Turn-1 Tier-1 promotion) and opt-in `[effective_routing]` configuration for mass-based search-regime routing, plus `--pool-file` support in `scripts/floor_analysis.py`. Default `config/prior.toml` behavior is unchanged unless opted in.

### Changed

- Substantially sped up live predictive suggestions, exact endgame search, and backtests with identical outputs under the default configuration: packed active-subset pattern slices for recursive L2 cache locality, parallel Rayon root evaluation, touched-bucket exact bounds with partition deduplication, fast-path ranking and fallback partitioning, and thin LTO release builds (`OLATE:10001` warm suggestions drop from 792.8 ms to 17.5 ms for top-1 and 1,212.0 ms to 35.9 ms for top-5; a 30-day development backtest drops from 13.46 s to 1.69 s on the reference Windows machine).
- Improved GUI responsiveness by replacing mutex polling during background search cancellation with lock-free atomic generations, triggering immediate UI wakeups on worker completion, and loading optional formal artifacts without restarting the predictive worker.
- Updated Cargo dependencies (`clap` 4.6.10, `sha2` 0.11.3, `rustc-hash` 2.1.4, `hyper` 1.13.1, `ab_glyph` 0.2.33, `owned_ttf_parser` 0.25.3, `serde` 1.0.230, `async-executor` 1.14.1, `pin-project-lite` 0.2.19), removing unmaintained `pin-utils` and all yanked lockfile entries.

### Security

- Patched RustSec advisories in `Cargo.lock`: `quinn-udp` 0.5.16 (`RUSTSEC-2026-0538`), `serde_json` 1.0.157 (`RUSTSEC-2026-0649`, `RUSTSEC-2026-0650`, `RUSTSEC-2026-0659`), `url` 2.5.9 (`RUSTSEC-2026-0592`), and `rustix` 1.1.6 (`RUSTSEC-2026-0486`).
- Documented `chrono` 0.4.45 (`RUSTSEC-2026-0543`, unmaintained with no security vulnerability) alongside existing transitive maintenance exceptions in `docs/DEPENDENCIES.md`.

## [1.0.0] - 2026-11-01

### Added

- Initial public release of Maybe Wordle with the date-bounded predictive solver (`config/prior.toml`), desktop GUI (`maybe-wordle-gui`), CLI (`maybe-wordle`), NYT daily history sync, optional opener and reply caches, rolling-origin and once-only sealed evaluation tooling, and independent formal-policy construction and verification for tractable models.
- Windows release executables (`maybe-wordle.exe` and `maybe-wordle-cli.exe`) with SHA-256 checksums.

[1.1.0]: https://github.com/FueledByRedBull/maybe-wordle/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/FueledByRedBull/maybe-wordle/releases/tag/v1.0.0
