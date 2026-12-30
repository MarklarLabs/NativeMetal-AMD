# NativeMetal-AMD GFX12 Compiler Structure (`air/` + `amd/`)

`NativeMetal-AMD` combines the shared backend-neutral `air/` frontend (merged from `InSnh-Gd/NativeMetal`) with the AMD RDNA / GFX12 (`CHIP_GFX1200` / Navi 44 and `CHIP_GFX1201` / Navi 48) Mesa NIR/ACO backend under `amd/`, implementing a zero-`libLLVM`, zero-SPIR-V `AIR -> Mesa NIR -> ACO -> GFX12 ISA` compiler.

`amd/compiler/sources.mk` includes `../../air/compiler/sources.mk` so both `amd/tests/Makefile` and downstream consumers pull one canonical frontend + backend compilation-unit list.

## Shared Frontend (`air/compiler/`, namespace `nm::air`)

| Header / Directory | Responsibilities |
| --- | --- |
| `nm_mtlb_parser.{h,cpp}` | Apple `MTLB` Metal library container parser (`MTLB` / FAT32, SHA-256 function index, fail-closed bounds checks). |
| `nm_air_module.h` | In-memory LLVM/AIR IR data model (types, layouts, constants, globals, functions, basic blocks, instructions, metadata). |
| `nm_bitcode_reader.h` + `bitcode/` | Zero-`libLLVM` LLVM/AIR bitcode stream decoder (`nm_bitcode_stream.cpp`, `nm_bitcode_tables.cpp`, `nm_bitcode_func.cpp`). |
| `nm_air_metadata.{h,cpp}` | Apple AIR metadata extractor (`!air.kernel`, `!air.vertex`, `!air.fragment`, function constants, inline samplers, `simdgroup=32` detection). |
| `nm_air_mpp.{h,cpp}` | Verified MPP matrix multiply shape, input type, output precision, and logical SIMD group count. |
| `nm_air_log.{h,cpp}` | Shader `os_log` record layout and format-string extraction. |
| `nm_vertex_format.h`, `nm_vertex_fetch.h` | Shared vertex format enum (`NmVertexFormat`) and bounded buffer fetch NIR builders (`nm::gfx_detail`). |
| `nm_partial_threadgroup.h` | Shared ragged-dispatch threadgroup shape retention policy (`nm_partial_tg_keeps_shape`). |
| `nm_mesa_nir_opts.h` | Shared undef PHI-cycle cleanup (`nm_mesa_opt_undef_phi_cycles`). |
| `nm_air_to_nir.h` + `air_to_nir/` | Backend-neutral AIR-to-NIR lowerer parameterized by `NmAirCompilerOptions` (populated for AMD GFX12 via `gm_mesa_make_amd_air_compiler_options()`). |

## AMD Backend Public Headers (`amd/compiler/`)

| Header | Responsibilities |
| --- | --- |
| `gm_mesa_aco_bridge.h` | Compile-time Mesa 27 C++/C struct ABI locks, `gm_mesa_make_amd_air_compiler_options()`, GFX12 16-SGPR compute ABI, software partial-threadgroup lowering, NIR/ACO compilation, `nir_serialize`/`nir_deserialize`, and WMMA coalescing. |
| `gm_mesa_gfx_bridge.h` | GFX12 NGG vertex and pixel shader I/O linking, attribute ring ABI, VS/FS ACO compilation, and standalone VS prolog / PS prolog / PS epilog parts. |
| `gm_fsr3_slots.h` | Canonical FSR 3.1.6 buffer binding -> Stage Binding Table slot map shared between compiler and runtime. |
| `gm_ngg_cull_state.h` | Draw-state packing for GFX12 NGG primitive culling (`kGmStageTableNggcSettingsOffset`, `kGmStageTableNggcViewportOffset`). |
| `gm_nir_meta_compute.h` | Pure `nir_builder` compute meta shaders (blit/copy/fill, Metal 4 indirect/arg-summary, WMMA GEMM, MLFG, denoisers, MPS Conv2D, GPU ICB expanders). |
| `gm_nir_meta_gfx.h` | Pure `nir_builder` graphics meta shaders (fullscreen triangle, MSAA resolves, color/depth clears). |
| `sources.mk` | Canonical source manifest including `../../air/compiler/sources.mk` (`AIR_FRONTEND_SRCS`) plus `ACO_BRIDGE_SRCS`, `GFX_BRIDGE_SRCS`, `META_COMPUTE_SRCS`, and `META_GFX_SRCS`. |

## AMD Backend Implementation Units (`amd/compiler/`)

### 1. Mesa NIR/ACO Compute Bridge (`amd/compiler/aco_bridge/`)
| Unit | Responsibilities |
| --- | --- |
| `gm_mesa_aco_internal.h` | Shared internal callback struct and ABI helpers. |
| `gm_mesa_aco_target_partial.cpp` | GFX12 target init (`glsl_type_singleton_init_or_ref`), ABI snapshot, wave-size policy, post-AIR NIR cleanup, and software partial-threadgroup lowering. |
| `gm_mesa_aco_descriptors.cpp` | 16-SGPR compute argument ABI builder and Stage Table / inline-SGPR / Tier-2 clamped descriptor lowering (preserving K$ coherence). |
| `gm_mesa_aco_compile.cpp` | Compute NIR optimization & ACO lowering pipeline, `nir_serialize`/`nir_deserialize`, and `gm_mesa_opt_wmma_coalesce()`. |
| `gm_mesa_aco_fsr3.cpp` | Reusable FSR 3.1.6 pre-ACO deref-to-Stage-Table lowering adapter (`gm_mesa_lower_fsr3_nir_for_gfx12()`) without `libvtn` or SPIR-V. |
| `gm_mesa_aco_rt.cpp` | GFX12 BVH8 dual-stack ray query lowering (single-level HW LDS `bvh_stack_rtn_amd` vs multi-level MLAS software scratch/LDS stack) and ACO native indirect-call IFT/VFT validator & builder. |

### 2. Mesa NIR/ACO GFX12 Graphics Bridge (`amd/compiler/gfx_bridge/`)
| Unit | Responsibilities |
| --- | --- |
| `gm_mesa_gfx_internal.h` | Internal graphics callback struct and VS/PS argument/lowering helpers. |
| `gm_mesa_gfx_abi_io.cpp` | ACO binary callback, GFX12 NGG VS / PS argument layouts, `SPI_SHADER_COL_FORMAT` mapping, and VS-to-PS I/O linking. |
| `gm_mesa_gfx_lower.cpp` | GFX12 NGG vertex & pixel shader NIR lowering and full paired `gm_mesa_compile_graphics_gfx12()` compilation (`wgp_mode = false`). |
| `gm_mesa_gfx_ordered.cpp` | Ordered section of pixel shaders with raster order groups. |
| `gm_mesa_gfx_mesh_tess.cpp` | GFX12 Task (`ac_nir_lower_task_outputs_to_mem`), NGG Mesh (`ac_nir_lower_mesh_inputs_to_mem` + `ac_nir_lower_ngg_mesh`, 256-prim cap), and NGG TES (`ac_nir_lower_tes_inputs_to_mem`) compilation. |
| `gm_mesa_gfx_parts.cpp` | Standalone GFX12 VS prolog, PS prolog, and PS epilog part compilation. |

### 3. Pure `nir_builder` Meta Shaders (`amd/compiler/meta_compute/` & `gm_nir_meta_gfx.cpp`)
| Unit | Responsibilities |
| --- | --- |
| `meta_compute/gm_nir_meta_internal.h` | Shared Stage-Table slot handle, SSBO helper, and workgroup/subgroup shared-memory barrier builders. |
| `meta_compute/gm_nir_meta_blit.cpp` | Vectorized `buffer_copy`, `buffer_fill`, and generic `image_copy` compute meta shaders. |
| `meta_compute/gm_nir_meta_mtl4.cpp` | Metal 4 `mtl4_indirect_threads` (24B -> 12B) and `arg_summary` canonical `nir_builder` shaders. |
| `meta_compute/gm_nir_meta_ai_fx.cpp` | GFX12 Wave32 16x16x16 WMMA `mlx_gemm_wmma` (FP16/BF16/INT8/UINT8/FP8 E4M3/FP8 E5M2, NN/NT/TN/TT, bias+ReLU), `mlfg_wmma_block`, `spatial_denoise`, `temporal_denoise`, and `mps_conv2d_wmma`. |
| `meta_compute/gm_nir_meta_icb.cpp` | Class A pure `nir_builder` GPU ICB PM4 expanders (`icb_expand_compute` 56-dw / `icb_expand_draw` 96-dw, `PARTIAL_TG_EN=0`, multi-dw `NOP` fail-closed slots, IB chain tail). |
| `gm_nir_meta_gfx.cpp` | Fullscreen triangle, MSAA resolve, and color/depth clear graphics meta shaders. |

## Verification & Governance (`amd/tests/`, `amd/docs/`, `amd/tools/`)

- `amd/tests/Makefile`: Delegates standalone parser/fuzzer suites to `../../air/tests/`, assembles fixtures from `../../air/tests/fixtures/`, and runs ABI, E2E, compute features, GFX12 graphics, AI/WMMA/Metal 4, mesh/tess/tile/ICB, ray-tracing, and barycentric-pull suites on both Debug and Release Mesa.
- `amd/docs/INVARIANTS.md`: Permanent compiler invariants and regression test index.
- `amd/tools/check-hygiene.sh`: Public-hygiene, zero-SPIR-V/zero-LLVM, `sources.mk` parity, file-size ceiling, and commit-message hygiene CI check.
