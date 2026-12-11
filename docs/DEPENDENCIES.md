# Dependency and workflow policy

`Cargo.lock` is authoritative. CI uses Rust 1.97.0 and locked Cargo commands;
`rust-toolchain.toml` selects the same local compiler and components. Correctness
checks run on Windows, Linux and macOS without opening a native window. Native
interactive GUI acceptance is separate and is not implied by a headless build.

CI uses Cargo's `line-tables-only` test debug information. This retains file/line
backtraces but avoids repeatedly hashing bulky embedded DWARF in the executable
identity checks. The test command additionally applies
`--config 'profile.test.package.sha2.opt-level=3'`: only the existing SHA-256
dependency is optimized to reduce full-file hashing overhead in tiny fixture budgets.
Application test code stays unoptimized. Debug assertions, overflow checks,
test concurrency, executable-content rechecks and cumulative deadlines are unchanged;
release builds, dependency versions and application behavior are unaffected.
See [Cargo profile debug settings and package overrides](https://doc.rust-lang.org/cargo/reference/profiles.html).

The independent dependency workflow runs on relevant pull requests, weekly and
on demand. It installs the pinned `cargo-audit` 0.22.2 with its lockfile, checks
this repository's complete lockfile against current RustSec data, and fails on
vulnerabilities or unreviewed warnings. Database/network failure is not a pass.
It does not install or upgrade application dependencies.

GitHub Actions are pinned to full commit IDs. Weekly Dependabot pull requests
cover those action revisions and Cargo dependencies; updates still need human
review and the locked correctness gates. Review an action's source and changes,
including its nested actions, before updating its pin. Audit-tool and compiler
pins are reviewed explicitly alongside dependency changes; they do not float.
This policy is not a comprehensive license audit or a proof that dependencies
have no unknown vulnerabilities.

## Reviewed maintenance warnings

The 2026-12-11 check of the actual lockfile (518 crate dependencies) with
`cargo-audit` 0.22.2, after the v1.1.0 updates listed below, passed the
warning-denied command with zero vulnerabilities, zero soundness warnings, zero
yanked crates, and five documented maintenance exceptions, against 1,641
advisories. Database revision:
`9af89d8dc6de67777f9d58b78106c8add835ea2b` (2026-12-11). Earlier recorded checks
used `57dcc0f2192e025138907a495c1ac9a7e1e3e123` (2026-10-12),
`7eebec69c352c7191b1f13eb95dd510eeca5d1de` (earlier 2026-10-12), and
`ef6173cbc5c50ec8166f9a5b28f07834144373ee` (2026-10-05).

| Advisory | Locked package | Review and disposition |
| --- | --- | --- |
| [RUSTSEC-2026-0192](https://rustsec.org/advisories/RUSTSEC-2026-0192.html) | `ttf-parser` 0.25.1 | Unmaintained transitive font parser. `epaint` 0.36 renders text with `skrifa` and no longer uses `ab_glyph`. The remaining path is `winit` 0.30.13, `sctk-adwaita` 0.10.1, `ab_glyph` 0.2.33, `owned_ttf_parser` 0.25.3: the Wayland window-decoration title font, on Linux and BSD targets only. The audit scans the whole lockfile, so the exception stays although Windows and macOS builds do not compile the parser. Keep it visible as dependency debt; do not claim the parser is risk-free. Removing it needs an upstream `winit` or `sctk-adwaita` release without `ab_glyph`. |
| [RUSTSEC-2026-0370](https://rustsec.org/advisories/RUSTSEC-2026-0370.html), [RUSTSEC-2026-0371](https://rustsec.org/advisories/RUSTSEC-2026-0371.html), [RUSTSEC-2026-0372](https://rustsec.org/advisories/RUSTSEC-2026-0372.html) | `zvariant` 5.15.0, `zbus_names` 4.3.4, `zvariant_derive` 5.15.0 | Unmaintained, with no patched version: these crates merged into `zbus` 6. They arrive through `eframe`, `egui-winit`, `accesskit_winit` and `accesskit_unix`, the Linux and BSD accessibility bridge. `cargo tree --locked -i zvariant` prints nothing on Windows, so the released executables do not contain them. Removing them needs an upstream `accesskit` release on `zbus` 6. |
| [RUSTSEC-2026-0543](https://rustsec.org/advisories/RUSTSEC-2026-0543.html) | `chrono` 0.4.45 | Direct dependency marked unmaintained on 2026-09-14 with no reported security vulnerability. `chrono::NaiveDate` and serde date formatting are used across 18 source and test modules; migrating to `jiff` or `time` is deferred out of the v1.1.0 release to keep serialized formats and public APIs unchanged. Revisit on any future major release or if a security advisory is filed. |

Only these advisory IDs are ignored by the warning-denied job. New advisories
fail the job. Do not add broad package ignores, suppress database errors, or
label an unreviewed exception as a clean audit.

Lockfile changes on 2026-12-11, for v1.1.0:

- `quinn-udp` 0.5.14 to 0.5.16 for RUSTSEC-2026-0538.
- `serde_json` 1.0.154 to 1.0.157 for RUSTSEC-2026-0649, RUSTSEC-2026-0650 and
  RUSTSEC-2026-0659.
- `url` 2.5.8 to 2.5.9 (with `form_urlencoded` 1.2.2 to 1.2.3) for
  RUSTSEC-2026-0592.
- `rustix` 1.1.4 to 1.1.6 for RUSTSEC-2026-0486.
- `hyper` 1.8.1 to 1.13.1 (with `want` 0.3.1 to 0.3.2), which dropped
  unmaintained `pin-utils` 0.1.0 (RUSTSEC-2026-0441) and duplicate
  `windows-sys` 0.60.2 / `windows-targets` 0.53.5 entries.
- Cleared all yanked crates: `serde`, `serde_core` and `serde_derive` 1.0.229 to
  1.0.230; `async-executor` 1.14.0 to 1.14.1; `pin-project-lite` 0.2.17 to
  0.2.19; `owned_ttf_parser` 0.25.1 to 0.25.3 (with `ab_glyph` 0.2.32 to
  0.2.33).
- The open Dependabot updates: `clap` 4.6.7 to 4.6.10 (`clap_builder` 4.6.10,
  `clap_derive` 4.6.9, `proc-macro2` 1.0.107, `quote` 1.0.47, `syn` 3.0.10),
  `sha2` 0.11.0 to 0.11.3, and `rustc-hash` 2.1.3 to 2.1.4.

Lockfile changes on 2026-11-01, for v1.0.0:

- `rustls` 0.23.45 to 0.23.46, `rustls-webpki` 0.103.15 to 0.103.16 and
  `webpki-roots` 1.0.6 to 1.0.11, for RUSTSEC-2026-0346 through 0349,
  RUSTSEC-2026-0381 and RUSTSEC-2026-0382.
- `tokio` 1.50.0 to 1.54.1 (with `mio` 1.1.1 to 1.2.4) for RUSTSEC-2026-0386.
- `clipboard-win` 5.4.1 to 5.4.3, because 5.4.1 was yanked.
- The open Dependabot updates: `chrono` 0.4.45, `clap` 4.6.7 and `serde_json`
  1.0.154.

Lockfile changes on 2026-10-12, all before the prospective freeze was made:

- `eframe` 0.32.3 to 0.36.2 (minimum Rust 1.95). The text stack is now
  `skrifa`, `harfrust` and `vello_cpu`, and eframe's default renderer is wgpu
  instead of glow. The `windows` crate is locked at the single version 0.62.2
  that `wgpu-hal` requires. `paste` 1.0.15 left the lockfile, so its former
  RUSTSEC-2024-0436 exception was dropped. Native GUI acceptance was repeated
  on the resulting build; see
  [EXPERIMENTS.md](EXPERIMENTS.md#october-12-native-acceptance).
- The three open Dependabot updates: `rayon` 1.11.0 to 1.12.0, `serde` 1.0.228
  to 1.0.229 and `toml` 0.8.23 to 1.0.6.
- `quinn-proto` 0.11.15 to 0.11.19, which also moves `rand` 0.9.3 to 0.10.3.
  Five advisories published after the morning check (RUSTSEC-2026-0338 through
  RUSTSEC-2026-0342) name 0.11.15. The crate is locked only through
  `reqwest`'s optional HTTP/3 support, which this project does not enable:
  `cargo tree --locked --target all --invert quinn-proto` prints nothing and
  the release executables were byte-identical before and after. The lockfile
  entry was updated instead of adding an exception.

Local reproduction:

```powershell
cargo audit --file Cargo.lock --deny warnings --ignore RUSTSEC-2026-0192 --ignore RUSTSEC-2026-0370 --ignore RUSTSEC-2026-0371 --ignore RUSTSEC-2026-0372 --ignore RUSTSEC-2026-0543
cargo tree --locked --target all --invert ttf-parser@0.25.1
```

Sources: [RustSec tooling](https://rustsec.org/) and
[GitHub Dependabot configuration](https://docs.github.com/en/code-security/reference/supply-chain-security/dependabot-options-reference).
