# Security Policy

## Reporting a Vulnerability

Do **not** open a public GitHub issue for security vulnerabilities.

Report suspected vulnerabilities privately through [GitHub Private Vulnerability Reporting](https://github.com/MarklarLabs/NativeMetal-AMD/security/advisories/new). Include:

- Affected component (`air/` parser/bitcode/AIR-to-NIR frontend, `amd/compiler/aco_bridge/`, `amd/compiler/gfx_bridge/`, or `amd/compiler/meta_compute/`)
- Commit SHA (`git rev-parse HEAD`), target AMD GPU family, and Mesa build configuration
- Minimal proof-of-concept `.metallib`, `.bc`, or `.ll` input and reproduction command
- Impact assessment (out-of-bounds memory access, integer overflow, uncontrolled resource exhaustion, or malformed shader ISA / Stage Binding Table escape)

We aim to acknowledge reports within 5 business days and coordinate a fix before public disclosure.

## Security-Critical Trust Boundaries

- **Untrusted shader binary parsing (`air/`)**: `MTLB` / FAT32 slice bounds, SHA-256 verification, LLVM/AIR bitstream VBR/STRTAB bounds, and DoS budgets must fail closed before NIR construction.
- **C++ <-> Mesa C ABI layout boundary (`gm_mesa_aco_bridge.h`)**: `garnet_mesa_abi_flags.h` inclusion order and `static_assert` layout locks prevent silent struct-packing corruption across `libnir.a` and `libaco.a`.
- **Stage Binding Table & descriptor bounds (`gm_mesa_aco_descriptors.cpp`, `gm_mesa_gfx_lower.cpp`)**: Constant and dynamic buffer/texture/sampler/framebuffer-fetch slot indices, Tier-2 heap clamps, and bounded vertex fetches must never index outside the allocated Stage Binding Table or zero-length buffers.
- **Indirect ray-tracing & mesh/tessellation limits (`gm_mesa_aco_rt.cpp`, `gm_mesa_gfx_mesh_tess.cpp`)**: MLAS traversal depth caps, VFT/IFT remap validation, and hardware vertex/primitive caps must fail closed on invalid inputs.

## Sanitizer & Validation Posture

All standalone frontend tests and fuzzers run under Clang `ASan + UBSan`, and all AMD backend suites validate generated NIR and GFX12 ISA on both Debug (`nir_validate_shader`) and Release Mesa builds with `ACO_DEBUG=validateir,validatera`.
