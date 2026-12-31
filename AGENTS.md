# NativeMetal-AMD Local Workflow & Governance

## Scope & Upstream Boundary

- **Repository topology**: `origin` is `MarklarLabs/NativeMetal-AMD`; `upstream` is `InSnh-Gd/NativeMetal` (push disabled).
- **Shared frontend (`air/`)**: Consumed via `git merge upstream/main` from `InSnh-Gd/NativeMetal`. Land backend-neutral `MTLB`, bitcode, metadata, and `AIR -> NIR` changes in `InSnh-Gd/NativeMetal` first rather than diverging `air/` locally.
- **Upstream preservation**: Keep upstream `UniXNU/NativeMetal` directories (`cpp/`, `objc/`, `rust/`, `schema/`, `manifests/`, `linux-busybox/`, `tools/`, `.github/workflows/pr-checks.yml`, `.github/scripts/pr_guard.py`) untouched unless explicitly syncing upstream. Active AMD RDNA / GFX12 compiler work lives under `amd/`.
- **GitHub write boundary**: Never push, open PRs, tag, or comment on issues without explicit user permission.
- **Zero-SPIR-V & zero-LLVM runtime contract**: `air/compiler/` and `amd/compiler/` MUST NEVER link or reference `libLLVM`, `libvtn`, `spirv_to_nir`, or emit/embed SPIR-V magic (`0x07230203` / `0x03022307`). Built-in shaders are constructed directly with Mesa `nir_builder` and serialized via Mesa `nir_serialize`.

## Codebase Navigation, Anti-Regression & Modularity

- **Architecture & invariants first**: Before modifying any lowering pass, ABI layout, or Mesa bridge code, read `amd/STRUCTURE.md`, `amd/docs/INVARIANTS.md`, and `git log -n 10 --oneline` to confirm why existing choices exist.
- **No monolithic `.cpp` files**: Keep every implementation file under `air/compiler/` and `amd/compiler/` focused on a single subsystem responsibility and at or below **3,500 lines**. Maintain exact source parity in `amd/compiler/sources.mk` (which includes `../../air/compiler/sources.mk`).
- **Feature preservation & multi-SKU integrity**: Never silently disable or delete existing lowering features, fail-closed checks, or `=0` kill-switches (`GARNET_NO_SIMD_WMMA=1`, `GARNET_PARTIAL_TG_1D_TILES=1`, etc.), never add fake-success stubs, and never hardcode single-GPU assumptions (cover GFX1200, GFX1201, and harvested RB/CU SKUs). Record new bugfix invariants permanently in `amd/docs/INVARIANTS.md` alongside a regression test in `amd/tests/`.

## Public Repository Hygiene & Verification Gates

- **Hygiene gate**: Run `bash air/tools/check-hygiene.sh` and `bash amd/tools/check-hygiene.sh` before every commit. Never put private home paths, usernames, RFC 1918 IP addresses, or hardcoded Homebrew prefixes in tracked files or commit messages.
- **Dual-Mesa verification**: Every compiler change MUST pass standalone ASan+UBSan `air/tests` (`make -C amd/tests CXX=clang++ test fuzz`) AND pass on **both** Debug Mesa (`nir_validate_shader` active) and Release Mesa (`-DNDEBUG`) with `ACO_DEBUG=validateir,validatera`.
  - Linux (NixOS): wrap builds in `nix-shell -p clang gnumake python3 llvm libdrm libelf zstd zlib --run "..."` with `NIX_HARDENING_ENABLE=""` for `-O0` Debug targets.
  - Run `make -C amd/tests -j"$(nproc)" CXX=clang++ MESA_SRC=... MESA_BUILD_DEBUG=... MESA_BUILD_RELEASE=... test fuzz abi-debug abi-release e2e-debug e2e-release features-debug features-release graphics-debug graphics-release ai-wmma-debug ai-wmma-release mesh-tess-tile-debug mesh-tess-tile-release rt-debug rt-release bary-debug bary-release`.
