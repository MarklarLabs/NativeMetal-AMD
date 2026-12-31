# Contributing to NativeMetal-AMD

Thank you for contributing to [`MarklarLabs/NativeMetal-AMD`](https://github.com/MarklarLabs/NativeMetal-AMD), the `AIR -> Mesa NIR -> ACO` Metal shader compiler for AMD GPUs.

## Repository Topology & Upstream Boundaries

- **`air/` (shared frontend)**: Synced via `git merge` from [`InSnh-Gd/NativeMetal`](https://github.com/InSnh-Gd/NativeMetal) (`upstream/main`). Backend-neutral `MTLB`, bitcode, metadata, and `AIR -> NIR` changes belong in `InSnh-Gd/NativeMetal` first so `NativeMetal-AMD` and `NativeMetal-Intel` share one frontend cleanly.
- **`amd/` (AMD backend)**: Active AMD RDNA / GFX12 compiler bridge (`aco_bridge/`, `gfx_bridge/`, `meta_compute/`, `gm_nir_meta_gfx.{h,cpp}`, `amd/docs/`, `amd/tests/`, `amd/tools/`).
- **Upstream `UniXNU/NativeMetal` directories**: Keep `cpp/`, `objc/`, `rust/`, `schema/`, `manifests/`, `linux-busybox/`, `tools/`, `.github/workflows/pr-checks.yml`, and `.github/scripts/pr_guard.py` unmodified unless syncing upstream.

## Architectural, Clean-Room & Licensing Rules

1. **Zero `libLLVM`, Zero SPIR-V**: Never link or reference `libLLVM`, `libvtn`, `spirv_to_nir`, or SPIR-V magic/headers in `air/` or `amd/compiler/`. Built-in meta shaders are authored directly with Mesa `nir_builder`.
2. **Clean-Room & License Firewall** (see [Marklar Labs Charter](https://github.com/MarklarLabs/.github/blob/main/CHARTER.md)):
   - Frontend core (`air/`) and meta-shader sources remain `BSD-2-Clause-Patent`; standalone Mesa NIR/ACO bridge layers are `MIT`. Preserve per-file SPDX headers and `LICENSE`.
   - Never paste decompiler pseudocode, unpublished Apple private headers, or code from incompatible licenses (`GPL-3.0`, `APSL-2.0`, `MITNC`, or unlicensed trees).
3. **Modularity & Feature Preservation**:
   - Keep every `.cpp` unit under `air/compiler/` and `amd/compiler/` at or below **3,500 lines** and registered in `sources.mk`.
   - Never silently disable existing lowering features, fail-closed checks, or `=0` kill-switches. Record every new bugfix invariant in `amd/docs/INVARIANTS.md` alongside a permanent regression test in `amd/tests/`.
4. **Multi-SKU Generality**: Never hardcode single-GPU assumptions (e.g., fixed CU/RB counts or single-card MALL/LDS limits); cover both GFX1200 and GFX1201 including harvested SKUs.

## Local Verification Gates

Run both hygiene gates and the dual-Mesa Debug + Release test suites before opening a PR:

```bash
bash air/tools/check-hygiene.sh
bash amd/tools/check-hygiene.sh
make -C amd/tests -j"$(nproc)" CXX=clang++ test fuzz
make -C amd/tests -j"$(nproc)" CXX=clang++ \
  MESA_SRC=/path/to/mesa \
  MESA_BUILD_DEBUG=/path/to/mesa-build/debug \
  MESA_BUILD_RELEASE=/path/to/mesa-build/release \
  abi-debug abi-release e2e-debug e2e-release features-debug features-release \
  graphics-debug graphics-release ai-wmma-debug ai-wmma-release \
  mesh-tess-tile-debug mesh-tess-tile-release rt-debug rt-release bary-debug bary-release
```

On NixOS, wrap builds in `nix-shell -p clang gnumake python3 llvm libdrm libelf zstd zlib` with `NIX_HARDENING_ENABLE=""` for `-O0` Debug targets.

## Public Repository & Commit Hygiene

- Keep private workstation paths, usernames, RFC 1918 IP addresses, and hardcoded Homebrew prefixes out of tracked files and commit messages.
- Use concise conventional commit subjects (`feat(compiler): ...`, `fix(compiler): ...`, `perf(compiler): ...`, `chore(governance): ...`).
