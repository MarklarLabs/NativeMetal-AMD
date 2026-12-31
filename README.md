# NativeMetal-AMD

Standalone AMD RDNA 2–4 / GFX12 (`GFX1200` / `GFX1201`) Metal shader compiler under [`MarklarLabs`](https://github.com/MarklarLabs), implementing an `AIR -> Mesa NIR -> ACO -> GFX12 ISA` pipeline without `libLLVM` or SPIR-V (`libvtn`) for [`GarnetRadeonX9000` / `GarnetRX`](https://github.com/InSnh-Gd/GarnetRX) and `Galaxite`.

## Repository Topology, Provenance & Licensing

- **Shared AIR frontend (`air/`)**: Consumed via `git merge` from [`InSnh-Gd/NativeMetal`](https://github.com/InSnh-Gd/NativeMetal) (`upstream/main`), forked from [`UniXNU/NativeMetal`](https://github.com/UniXNU/NativeMetal). Upstream Adreno sources (`cpp/`, `objc/`, `rust/`, `schema/`, `manifests/`, `linux-busybox/`, `tools/`) remain unmodified for clean upstream merges.
- **AMD GFX12 backend (`amd/`)**: Standalone Mesa 27 NIR/ACO compute and graphics bridges, pure `nir_builder` meta shaders, invariants, hygiene checks, and dual-Mesa offline verification suites.
- **Sibling Intel backend**: [`MarklarLabs/NativeMetal-Intel`](https://github.com/MarklarLabs/NativeMetal-Intel) shares the same `air/` frontend for Mesa 27 `brw` + `jay`.
- **License**: `BSD-2-Clause-Patent` across `air/` and meta shaders (preserved in [`LICENSE`](LICENSE) and per-file SPDX headers); the standalone Mesa 27 NIR/ACO bridge layers (`amd/compiler/gm_mesa_*`, `aco_bridge/`, `gfx_bridge/`) are `MIT`-licensed. See the [Marklar Labs Charter](https://github.com/MarklarLabs/.github/blob/main/CHARTER.md).

## Compiler Layout (`air/` + `amd/`)

- `air/compiler/`: Shared backend-neutral `MTLB` / FAT32 parser (`nm_mtlb_parser`), zero-`libLLVM` LLVM bitstream reader (`bitcode/`), Apple AIR metadata/MPP/log extractors, ragged threadgroup policy (`nm_partial_threadgroup.h`), shared NIR cleanup (`nm_mesa_nir_opts.h`), and parameterized `AIR -> NIR` lowerer (`air_to_nir/`).
- `amd/compiler/`:
  - `sources.mk`: Canonical source manifest including `../../air/compiler/sources.mk` alongside AMD bridge and meta-shader units.
  - `gm_mesa_aco_bridge.h` + `aco_bridge/`: Mesa 27 C++ <-> C ABI layout locks, `gm_mesa_make_amd_air_compiler_options()`, GFX12 16-SGPR compute ABI, Stage Binding Table & Tier-2 descriptor lowering, software partial-threadgroup lowering, FSR 3.1.6 NIR adapter, BVH8 ray-query / indirect-callee lowering, and ACO compilation.
  - `gm_mesa_gfx_bridge.h` + `gfx_bridge/`: GFX12 NGG VS/PS, Task/Mesh, TES, raster-order groups, and standalone VS/PS prolog & epilog parts.
  - `gm_nir_meta_compute.h`, `meta_compute/`, `gm_nir_meta_gfx.{h,cpp}`: Pure `nir_builder` compute and graphics meta shaders (blit/copy/fill, Metal 4 indirect/arg-summary, WMMA GEMM, MLFG, denoisers, MPS Conv2D, GPU ICB expanders, fullscreen/MSAA/clear).
- `amd/STRUCTURE.md` & `amd/docs/INVARIANTS.md`: Subsystem ownership map and permanent GFX12 compiler invariants.
- `amd/tests/`: Dual-Mesa Debug (`nir_validate_shader`) + Release (`-DNDEBUG`) test suites with `ACO_DEBUG=validateir,validatera`, delegating standalone parser and bitcode fuzzing to `air/tests/`.

## Offline Build & Verification

```bash
# 1. Public-hygiene and architectural boundary checks
bash air/tools/check-hygiene.sh
bash amd/tools/check-hygiene.sh

# 2. Standalone parser and bitcode fuzzer tests (without Mesa, ASan + UBSan)
make -C amd/tests -j"$(nproc)" CXX=clang++ test fuzz

# 3. Full dual-Mesa AIR -> NIR -> ACO GFX1200/GFX1201 verification (without libvtn)
make -C amd/tests -j"$(nproc)" CXX=clang++ \
  MESA_SRC=/path/to/mesa \
  MESA_BUILD_DEBUG=/path/to/mesa-build/debug \
  MESA_BUILD_RELEASE=/path/to/mesa-build/release \
  abi-debug abi-release e2e-debug e2e-release features-debug features-release \
  graphics-debug graphics-release ai-wmma-debug ai-wmma-release \
  mesh-tess-tile-debug mesh-tess-tile-release rt-debug rt-release bary-debug bary-release
```

## Governance & Security

- Contribution workflow and clean-room rules: [CONTRIBUTING.md](CONTRIBUTING.md)
- Private vulnerability reporting: [SECURITY.md](SECURITY.md)
