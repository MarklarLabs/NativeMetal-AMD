## Summary

<!-- Describe what changed in `amd/` (or merged from `InSnh-Gd/NativeMetal`) and why. Reference related issues with `Fixes #...` or `Refs #...`. -->

## Verification Checklist

### Hygiene & Standalone Frontend Gates
- [ ] `bash air/tools/check-hygiene.sh` and `bash amd/tools/check-hygiene.sh` both pass (zero private paths/IPs/Homebrew prefixes, zero `libLLVM`/SPIR-V, `<= 3500` lines per `.cpp`, `sources.mk` parity)
- [ ] `make -C amd/tests CXX=clang++ test fuzz` passes under ASan + UBSan

### Dual-Mesa Debug & Release Verification
- [ ] Tested against **both** Debug Mesa (`nir_validate_shader` active) and Release Mesa (`-DNDEBUG`) with `ACO_DEBUG=validateir,validatera`:
  - `abi-debug` / `abi-release`
  - `e2e-debug` / `e2e-release`
  - `features-debug` / `features-release`
  - `graphics-debug` / `graphics-release`
  - `ai-wmma-debug` / `ai-wmma-release`
  - `mesh-tess-tile-debug` / `mesh-tess-tile-release`
  - `rt-debug` / `rt-release`
  - `bary-debug` / `bary-release`
- [ ] Recorded new bugfix invariants in `amd/docs/INVARIANTS.md` alongside a focused regression test in `amd/tests/`

### Upstream, ABI & License Boundaries
- [ ] Backend-neutral `air/` frontend changes are landed upstream in `InSnh-Gd/NativeMetal` and merged cleanly (not forked divergently in `NativeMetal-AMD`)
- [ ] Upstream `UniXNU/NativeMetal` directories (`cpp/`, `objc/`, `rust/`, `schema/`, `manifests/`, `linux-busybox/`, `tools/`, `.github/workflows/pr-checks.yml`, `.github/scripts/pr_guard.py`) remain untouched unless syncing upstream
- [ ] Zero `libLLVM`, `libvtn`, `spirv_to_nir`, or SPIR-V dependencies; zero silent disabling of lowering features or `=0` kill-switches
- [ ] `BSD-2-Clause-Patent` (frontend/meta) and `MIT` (Mesa NIR/ACO bridge) SPDX headers and clean-room rules preserved

### Public Repository Hygiene
- [ ] Zero private host paths, usernames, RFC 1918 IPs, or hardcoded Homebrew prefixes in tracked files or commit messages
