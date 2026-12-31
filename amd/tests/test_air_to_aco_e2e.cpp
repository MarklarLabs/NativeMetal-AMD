// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Full End-to-End AIR (.metallib / LLVM bitcode) -> NIR -> Debug nir_validate_shader
// -> Hoisted ac_nir_choose_subgroup_size / ac_nir_lower_cooperative_matrix
// -> ACO GFX1200/GFX1201 ISA verification test (zero libLLVM, zero SPIR-V / libvtn).

#include "gm_mesa_aco_bridge.h"

#include "nm_air_metadata.h"
#include "nm_air_to_nir.h"
#include "air_to_nir/nm_air_to_nir_internal.h"
#include "nm_bitcode_reader.h"
#include "nm_mtlb_parser.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

static int test_air_constant_contracts() {
    auto add_constant = [](nm::air::AirModule &mod, nm::air::AirConstant c) -> uint32_t {
        const uint32_t id = static_cast<uint32_t>(mod.values.size());
        const uint32_t index = static_cast<uint32_t>(mod.constants.size());
        mod.values.push_back({c.kind, c.type_id, index});
        mod.constants.push_back(std::move(c));
        return id;
    };

    nm::air::AirModule mod;
    nm::air::AirType i32;
    i32.kind = nm::air::TypeKind::Integer;
    i32.bit_width = 32u;
    nm::air::AirType f32;
    f32.kind = nm::air::TypeKind::Float;
    nm::air::AirType v2f32;
    v2f32.kind = nm::air::TypeKind::Vector;
    v2f32.elem_type = 1u;
    v2f32.count = 2u;
    nm::air::AirType i1;
    i1.kind = nm::air::TypeKind::Integer;
    i1.bit_width = 1u;
    mod.types = {i32, f32, v2f32, i1};

    const uint32_t two = add_constant(mod, {nm::air::ValueKind::ConstInt, 0u, 2u});
    const uint32_t three = add_constant(mod, {nm::air::ValueKind::ConstInt, 0u, 3u});
    nm::air::AirConstant mul;
    mul.kind = nm::air::ValueKind::ConstExprBinOp;
    mul.type_id = 0u;
    mul.opcode = 2u;
    mul.gep_src_type = 0x20u; /* Must not be mistaken for the ordinary sub-op. */
    mul.elems = {two, three};
    uint64_t scalar = 0u;
    std::vector<uint64_t> lanes;
    if (!nm::air::detail::air_test_fold_constant(mod, mul, scalar, lanes) || scalar != 6u || !lanes.empty()) {
        std::fprintf(stderr, "FAIL: AIR ordinary constexpr 2*3 did not fold to 6\n");
        return 1;
    }
    nm::air::AirConstant sub = mul;
    sub.opcode = 1u;
    sub.elems = {add_constant(mod, {nm::air::ValueKind::ConstInt, 0u, 4u}),
                 add_constant(mod, {nm::air::ValueKind::ConstInt, 0u, 1u})};
    if (!nm::air::detail::air_test_fold_constant(mod, sub, scalar, lanes) || scalar != 3u) {
        std::fprintf(stderr, "FAIL: AIR ordinary constexpr 4-1 did not fold to 3\n");
        return 1;
    }

    const uint32_t one_f = add_constant(mod, {nm::air::ValueKind::ConstFloat, 1u, 0x3F800000u});
    const uint32_t two_f = add_constant(mod, {nm::air::ValueKind::ConstFloat, 1u, 0x40000000u});
    nm::air::AirConstant fadd;
    fadd.kind = nm::air::ValueKind::ConstExprBinOp;
    fadd.type_id = 1u;
    fadd.opcode = 0u;
    fadd.gep_src_type = 0x20u;
    fadd.elems = {one_f, two_f};
    if (!nm::air::detail::air_test_fold_constant(mod, fadd, scalar, lanes) ||
        scalar != 0x40400000u || !lanes.empty()) {
        std::fprintf(stderr, "FAIL: AIR scalar FP constexpr 1.0+2.0 did not yield 0x40400000\n");
        return 1;
    }

    const uint32_t vec_a = add_constant(mod, {nm::air::ValueKind::ConstDataSeq, 2u, 0u, {},
                                               {0x3F800000u, 0x40000000u}});
    const uint32_t vec_b = add_constant(mod, {nm::air::ValueKind::ConstDataSeq, 2u, 0u, {},
                                               {0x40000000u, 0x40400000u}});
    nm::air::AirConstant vadd = fadd;
    vadd.type_id = 2u;
    vadd.elems = {vec_a, vec_b};
    if (!nm::air::detail::air_test_fold_vector_constant(mod, vadd, lanes) || lanes.size() != 2u ||
        lanes[0] != 0x40400000u || lanes[1] != 0x40A00000u) {
        std::fprintf(stderr, "FAIL: AIR vector FP constexpr folding did not preserve IEEE bits\n");
        return 1;
    }

    const uint32_t nan = add_constant(mod, {nm::air::ValueKind::ConstFloat, 1u, 0x7FC00000u});
    nm::air::AirConstant cmp;
    cmp.kind = nm::air::ValueKind::ConstExprBinOp;
    cmp.type_id = 3u;
    cmp.opcode = 6u; /* ordered-not-equal */
    cmp.gep_src_type = 0x100u | 17u; /* special CST_CE_CMP encoding */
    cmp.elems = {nan, one_f};
    std::vector<uint32_t> words(1u, 0u);
    if (!nm::air::detail::air_test_flatten_constant(mod, cmp, words) || (words[0] & 1u) != 0u) {
        std::fprintf(stderr, "FAIL: AIR fcmp one NaN,1.0 was not false (word=0x%08x)\n", words[0]);
        return 1;
    }
    std::puts("AIR_CONSTANT_CONTRACTS_PASS");
    return 0;
}

int test_bfloat_rte_conversion() {
    struct Case { uint32_t bits; uint16_t want; };
    static constexpr Case cases[] = {
        {0xBF0DC000u, 0xBF0Eu}, // -0.5537109375 rounds away from zero to even
        {0x3EE48000u, 0x3EE4u}, // exact midpoint rounds to even lower mantissa
        {0x3EE68000u, 0x3EE6u}, // exact midpoint rounds to even lower mantissa
        {0x7FC00000u, 0x7FC0u}, // quiet NaN stays a quiet NaN
        {0x7F800001u, 0x7FC0u}, // signaling NaN is quieted
        {0xFF800001u, 0xFFC0u}, // negative signaling NaN is quieted
        {0x7FFFFFFFu, 0x7FFFu}, // max-payload +NaN must not carry out of exponent
        {0xFFFFFFFFu, 0xFFFFu}, // max-payload -NaN must not wrap around zero
    };
    for (const Case &c : cases) {
        const uint16_t got = nm::air::detail::air_f32_bits_to_bfloat_rte(c.bits);
        if (got != c.want) {
            std::fprintf(stderr, "FAIL: bfloat RTE 0x%08x got=0x%04x want=0x%04x\n",
                         c.bits, got, c.want);
            return 1;
        }
    }
    glsl_type_singleton_init_or_ref();
    nir_shader_compiler_options opts = {};
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "bf16_rte");
    nir_def *tie = nm::air::detail::air_to_nir_f32_to_bfloat_rte(&b, nir_imm_float(&b, 0.4462890625f));
    const bool tie_ok = tie && nir_src_is_const(nir_src_for_ssa(tie)) &&
                        nir_src_as_uint(nir_src_for_ssa(tie)) == 0x3EE4u;
    static constexpr Case nir_nan_cases[] = {
        {0x7F800001u, 0x7FC0u},
        {0x7FFFFFFFu, 0x7FFFu},
        {0xFFFFFFFFu, 0xFFFFu},
    };
    bool nir_nan_ok = true;
    for (const Case &c : nir_nan_cases) {
        nir_def *d = nm::air::detail::air_to_nir_f32_to_bfloat_rte(&b, nir_imm_int(&b, static_cast<int>(c.bits)));
        const bool ok = d && nir_src_is_const(nir_src_for_ssa(d)) &&
                        nir_src_as_uint(nir_src_for_ssa(d)) == c.want;
        if (!ok) {
            std::fprintf(stderr, "FAIL: NIR bfloat NaN 0x%08x did not yield 0x%04x\n",
                         c.bits, c.want);
            nir_nan_ok = false;
        }
    }
    // Verify dynamic (non-constant) NaN arm shifts raw bits before the rounding add.
    nir_def *dyn_src = nir_load_subgroup_invocation(&b);
    nir_def *dyn = nm::air::detail::air_to_nir_f32_to_bfloat_rte(&b, dyn_src);
    bool dyn_ok = false;
    if (dyn && nir_def_is_alu(dyn)) {
        const nir_alu_instr *sel = nir_def_as_alu(dyn);
        if (sel->op == nir_op_bcsel && sel->src[1].src.ssa && nir_def_is_alu(sel->src[1].src.ssa)) {
            const nir_alu_instr *or_i = nir_def_as_alu(sel->src[1].src.ssa);
            const bool or_has_qnan =
                or_i->op == nir_op_ior && or_i->src[1].src.ssa &&
                nir_src_is_const(or_i->src[1].src) &&
                nir_src_as_uint(or_i->src[1].src) == 0x0040u;
            if (or_has_qnan && or_i->src[0].src.ssa && nir_def_is_alu(or_i->src[0].src.ssa)) {
                const nir_alu_instr *cv = nir_def_as_alu(or_i->src[0].src.ssa);
                if (cv->op == nir_op_u2u16 && cv->src[0].src.ssa && nir_def_is_alu(cv->src[0].src.ssa)) {
                    const nir_alu_instr *sh = nir_def_as_alu(cv->src[0].src.ssa);
                    nir_def *sh_in = sh->src[0].src.ssa;
                    while (sh_in && nir_def_is_alu(sh_in) && nir_def_as_alu(sh_in)->op == nir_op_mov)
                        sh_in = nir_def_as_alu(sh_in)->src[0].src.ssa;
                    dyn_ok = (sh->op == nir_op_ushr && sh_in == dyn_src &&
                              nir_src_is_const(sh->src[1].src) &&
                              nir_src_as_uint(sh->src[1].src) == 16u);
                }
            }
        }
    }
    ralloc_free(b.shader);
    glsl_type_singleton_decref();
    if (!tie_ok) {
        std::fprintf(stderr, "FAIL: NIR bfloat exact tie did not round to 0x3ee4\n");
        return 1;
    }
    if (!nir_nan_ok) return 1;
    if (!dyn_ok) {
        std::fprintf(stderr, "FAIL: dynamic NIR bfloat NaN arm does not shift raw bits before rounding\n");
        return 1;
    }
    std::puts("BF16_RTE_ROUNDING_PASS");
    return 0;
}

// Minimal SHA-256 for constructing valid MTLB archives with real HASH tags.
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf[64] = {};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t b[64]) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(b[i * 4]) << 24) | (uint32_t(b[i * 4 + 1]) << 16) |
                   (uint32_t(b[i * 4 + 2]) << 8) | uint32_t(b[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = bb; bb = a; a = t1 + t2;
        }
        h[0] += a; h[1] += bb; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t *p, size_t n) {
        total_bits += uint64_t(n) * 8u;
        while (n > 0) {
            size_t take = std::min(n, size_t(64) - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            n -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i)
            buf[56 + i] = uint8_t((total_bits >> (56 - i * 8)) & 0xFFu);
        compress(buf);
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = uint8_t((h[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = uint8_t((h[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = uint8_t((h[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = uint8_t(h[i] & 0xFFu);
        }
    }
};

static inline void put_le16(std::vector<uint8_t> &v, size_t off, uint16_t x) {
    v[off] = uint8_t(x & 0xFFu);
    v[off + 1] = uint8_t((x >> 8) & 0xFFu);
}
static inline void put_le32(std::vector<uint8_t> &v, size_t off, uint32_t x) {
    for (int i = 0; i < 4; ++i) v[off + i] = uint8_t((x >> (i * 8)) & 0xFFu);
}
static inline void put_le64(std::vector<uint8_t> &v, size_t off, uint64_t x) {
    for (int i = 0; i < 8; ++i) v[off + i] = uint8_t((x >> (i * 8)) & 0xFFu);
}
static inline void append_tag(std::vector<uint8_t> &v, const char tag[4], const void *data, uint16_t len) {
    v.insert(v.end(), tag, tag + 4);
    v.push_back(uint8_t(len & 0xFFu));
    v.push_back(uint8_t((len >> 8) & 0xFFu));
    const auto *p = static_cast<const uint8_t *>(data);
    v.insert(v.end(), p, p + len);
}

static std::vector<uint8_t> wrap_bc_darwin(const std::vector<uint8_t> &bc) {
    if (bc.size() >= 20u &&
        bc[0] == 0xDEu && bc[1] == 0xC0u && bc[2] == 0x17u && bc[3] == 0x0Bu) {
        return bc; // Already Darwin-wrapped by llvm-as for apple-macosx triple
    }
    std::vector<uint8_t> w(20u + bc.size(), 0u);
    put_le32(w, 0u, 0x0B17C0DEu);
    put_le32(w, 4u, 0u);
    put_le32(w, 8u, 20u);
    put_le32(w, 12u, static_cast<uint32_t>(bc.size()));
    put_le32(w, 16u, 0u);
    std::memcpy(w.data() + 20u, bc.data(), bc.size());
    return w;
}

static std::vector<uint8_t> build_mtlb_archive(const std::vector<std::string> &kernel_names,
                                               const std::vector<uint8_t> &raw_bc) {
    const auto wrapped = wrap_bc_darwin(raw_bc);
    uint8_t digest[32] = {};
    {
        Sha256 s;
        s.update(wrapped.data(), wrapped.size());
        s.finish(digest);
    }

    std::vector<uint8_t> fn_sec;
    std::vector<uint8_t> bc_sec;
    uint64_t bc_off = 0u;
    bc_sec.insert(bc_sec.end(), wrapped.begin(), wrapped.end());

    for (const auto &name : kernel_names) {
        std::vector<uint8_t> rec;
        rec.resize(4u, 0u); // size placeholder
        std::string n0 = name;
        n0.push_back('\0');
        append_tag(rec, "NAME", n0.data(), static_cast<uint16_t>(n0.size()));
        uint8_t ftype = 2u; // compute kernel
        append_tag(rec, "TYPE", &ftype, 1u);
        append_tag(rec, "HASH", digest, 32u);
        uint64_t mdsz = static_cast<uint64_t>(wrapped.size());
        append_tag(rec, "MDSZ", &mdsz, 8u);
        uint64_t offs[3] = {0u, 0u, bc_off};
        append_tag(rec, "OFFT", offs, 24u);
        rec.insert(rec.end(), {'E', 'N', 'D', 'T'});
        put_le32(rec, 0u, static_cast<uint32_t>(rec.size()));
        fn_sec.insert(fn_sec.end(), rec.begin(), rec.end());
    }
    fn_sec.insert(fn_sec.end(), {'E', 'N', 'D', 'T'});

    const uint64_t hdr_sz = 88u;
    const uint64_t fn_off = hdr_sz;
    const uint64_t fn_len = fn_sec.size();
    const uint64_t bc_sec_off = fn_off + 4u + fn_len;
    const uint64_t total_sz = bc_sec_off + bc_sec.size();

    std::vector<uint8_t> out(static_cast<size_t>(total_sz), 0u);
    std::memcpy(out.data(), "MTLB", 4u);
    put_le16(out, 4u, 1u); // platform = macOS
    put_le16(out, 6u, 2u); // major = 2
    put_le16(out, 8u, 8u); // minor = 8
    out[10] = 0u;
    out[11] = 1u;
    put_le16(out, 12u, 15u);
    put_le16(out, 14u, 0u);
    put_le64(out, 16u, total_sz);
    put_le64(out, 24u, fn_off);
    put_le64(out, 32u, fn_len);
    put_le64(out, 72u, bc_sec_off);
    put_le64(out, 80u, bc_sec.size());
    put_le32(out, static_cast<size_t>(fn_off), static_cast<uint32_t>(kernel_names.size()));
    std::memcpy(out.data() + fn_off + 4u, fn_sec.data(), fn_sec.size());
    std::memcpy(out.data() + bc_sec_off, bc_sec.data(), bc_sec.size());
    return out;
}

static bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg(0, std::ios::end);
    const auto sz = ifs.tellg();
    if (sz <= 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

struct StageTableComputeArgs {
    struct ac_shader_args ac = {};
    struct ac_arg stage_table_va = {};
};

static StageTableComputeArgs make_stage_table_args(const struct radeon_info &rad_info) {
    StageTableComputeArgs out;
    /* s[0:1]: 64-bit GPU VA of Garnet Stage Binding Table */
    ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.stage_table_va);
    /* s[2:4]: num_work_groups (for grid size queries if present) */
    ac_add_arg(&out.ac, AC_ARG_SGPR, 3, AC_ARG_VALUE, &out.ac.num_work_groups);
    /* System SGPRs: workgroup IDs (x, y, z) */
    ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.workgroup_ids[0]);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.workgroup_ids[1]);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.workgroup_ids[2]);
    /* VGPR: GFX12 packed local invocation IDs in v0 */
    if (rad_info.compiler_info.local_invocation_ids_packed) {
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_ids_packed);
    } else {
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_x);
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_y);
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_z);
    }
    return out;
}

static unsigned count_cf_loops_in_list(const struct exec_list *list) {
    unsigned loops = 0;
    foreach_list_typed (nir_cf_node, node, node, list) {
        if (node->type == nir_cf_node_loop) {
            ++loops;
            nir_loop *loop = nir_cf_node_as_loop(node);
            loops += count_cf_loops_in_list(&loop->body);
        } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            loops += count_cf_loops_in_list(&nif->then_list);
            loops += count_cf_loops_in_list(&nif->else_list);
        }
    }
    return loops;
}

static unsigned count_nir_loops(const nir_shader *nir) {
    unsigned loops = 0;
    nir_foreach_function_impl (impl, nir) {
        loops += count_cf_loops_in_list(&impl->body);
    }
    return loops;
}

static bool has_cfg_pc_var(const nir_shader *nir) {
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_function_temp_variable (var, impl) {
            if (var->name && std::strstr(var->name, "cfg_pc") != nullptr)
                return true;
        }
    }
    return false;
}

// Verify K$ coherence invariant: device SSBO loads may only carry ACCESS_CAN_REORDER
// when also proven ACCESS_NON_WRITEABLE (CFG-RO direct device const) and never coherent/volatile.
static bool verify_kcache_coherence_pre_lowering(const nir_shader *nir,
                                                 unsigned &out_ssbo_loads,
                                                 unsigned &out_ubo_loads) {
    out_ssbo_loads = 0;
    out_ubo_loads = 0;
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic == nir_intrinsic_load_ssbo) {
                    ++out_ssbo_loads;
                    const unsigned acc = static_cast<unsigned>(nir_intrinsic_access(intr));
                    if ((acc & ACCESS_CAN_REORDER) &&
                        (!(acc & ACCESS_NON_WRITEABLE) || (acc & (ACCESS_COHERENT | ACCESS_VOLATILE))))
                        return false;
                } else if (intr->intrinsic == nir_intrinsic_load_ubo) {
                    ++out_ubo_loads;
                }
            }
        }
    }
    return true;
}

static int run_air_e2e_for_family(const std::vector<uint8_t> &mtlb_bytes,
                                  enum radeon_family family,
                                  const char *family_name) {
    struct radeon_info rad_info = {};
    nir_shader_compiler_options nir_opts = {};
    if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
        std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(%s)\n", family_name);
        return 1;
    }

    nm::air::MtlbArchive arch;
    std::string err;
    if (!nm::air::parse_mtlb(mtlb_bytes.data(), mtlb_bytes.size(), true, arch, err)) {
        std::fprintf(stderr, "FAIL: parse_mtlb(%s): %s\n", family_name, err.c_str());
        return 1;
    }

    nm::air::NmAirCompilerOptions comp_opts = gm_mesa_make_amd_air_compiler_options(nullptr);
    comp_opts.nir_options = &nir_opts;
    comp_opts.max_shared_memory_bytes = 65536u;
    comp_opts.default_wave_size = 64u;
    comp_opts.simdgroup_wave_size = 32u;

    struct KernelCase {
        const char *name;
        unsigned expected_wave;
        bool expect_simd32;
        bool expect_loop;
        bool expect_ubo;
        const char *expected_isa_substr;
    };
    const KernelCase cases[] = {
        {"vec_add_kernel", 64u, false, false, false, "v_add_f32"},
        {"loop_accum_kernel", 64u, false, true, true, "s_cbranch"},
        {"simd_ballot_kernel", 32u, true, false, false, "s_endpgm"},
        {"simd_fill_default_width_kernel", 32u, true, false, false, "bpermute"},
        {"simd_fill_u32_kernel", 32u, true, false, false, "bpermute"},
        {"simd_fill_v4f16_kernel", 32u, true, false, false, "bpermute"},
        {"bf16_convert_kernel", 64u, false, false, false, "s_endpgm"},
        {"wide_vec64_phi_spill_kernel", 64u, false, false, false, "s_endpgm"},
        {"agx3_yield_kernel", 64u, false, false, false, "s_endpgm"},
        {"struct_align_copy_kernel", 64u, false, false, false, "s_endpgm"},
        {"packed_struct_align1_kernel", 64u, false, false, false, "s_endpgm"},
        {"memset_word_kernel", 64u, false, false, false, "s_endpgm"},
        {"atan2_fast_pow_kernel", 64u, false, false, false, "s_endpgm"},
        {"texture_feedback", 64u, false, false, false, "tfe"},
    };

    for (const auto &kc : cases) {
        const auto *fn = arch.find_function(kc.name);
        if (!fn || !fn->has_bitcode) {
            std::fprintf(stderr, "FAIL: %s missing kernel %s in MTLB\n", family_name, kc.name);
            return 1;
        }

        nm::air::AirModule mod;
        if (!nm::air::parse_air_bitcode(fn->bitcode_ptr, fn->bitcode_size, mod, err)) {
            std::fprintf(stderr, "FAIL: parse_air_bitcode(%s/%s): %s\n",
                         family_name, kc.name, err.c_str());
            return 1;
        }

        if (!nm::air::parse_air_metadata(mod, err)) {
            std::fprintf(stderr, "FAIL: parse_air_metadata(%s/%s): %s\n",
                         family_name, kc.name, err.c_str());
            return 1;
        }

        const nm::air::AirEntryPointMeta *entry = nullptr;
        for (const auto &e : mod.entries) {
            if (e.func_name == kc.name) {
                entry = &e;
                break;
            }
        }
        if (!entry) {
            std::fprintf(stderr, "FAIL: %s missing AirEntryPointMeta for %s\n",
                         family_name, kc.name);
            return 1;
        }

        nm::air::NmAirLoweringOptions lopts;
        lopts.bindless = true;
        lopts.allow_fp16 = true;
        nm::air::NmAirNirOutput lowered = nm::air::lower_air_to_nir(comp_opts, mod, *entry, lopts);
        if (lowered.status != nm::air::NM_AIR_OK || !lowered.nir) {
            std::fprintf(stderr, "FAIL: lower_air_to_nir(%s/%s): status=%d err=%s\n",
                         family_name, kc.name, static_cast<int>(lowered.status),
                         lowered.error_detail.c_str());
            return 1;
        }

        nir_shader *nir = lowered.nir;

        if (lowered.meta.requires_simdgroup_32 != kc.expect_simd32) {
            std::fprintf(stderr, "FAIL: %s/%s requires_simdgroup_32=%d expected=%d\n",
                         family_name, kc.name,
                         lowered.meta.requires_simdgroup_32 ? 1 : 0,
                         kc.expect_simd32 ? 1 : 0);
            ralloc_free(nir);
            return 1;
        }

        if (std::strcmp(kc.name, "simd_fill_default_width_kernel") == 0 ||
            std::strcmp(kc.name, "simd_fill_u32_kernel") == 0 ||
            std::strcmp(kc.name, "simd_fill_v4f16_kernel") == 0) {
            unsigned shuffles = 0;
            nir_foreach_function_impl (impl, nir) {
                nir_foreach_block (block, impl) {
                    nir_foreach_instr (instr, block) {
                        if (instr->type != nir_instr_type_intrinsic) continue;
                        const auto *intrin = nir_instr_as_intrinsic(instr);
                        if (intrin->intrinsic == nir_intrinsic_shuffle) ++shuffles;
                    }
                }
            }
            const unsigned expected =
                std::strcmp(kc.name, "simd_fill_default_width_kernel") == 0 ? 2u
                : (std::strcmp(kc.name, "simd_fill_u32_kernel") == 0 ? 6u : 8u);
            if (shuffles != expected) {
                std::fprintf(stderr, "FAIL: %s/%s expected %u lowered simd fill shuffles, got %u\n",
                             family_name, kc.name, expected, shuffles);
                ralloc_free(nir);
                return 1;
            }
        }

        if (std::strcmp(kc.name, "bf16_convert_kernel") == 0) {
            unsigned bf2f = 0, f2bf = 0, nan_selects = 0, rounds = 0;
            nir_foreach_function_impl (impl, nir) {
                nir_foreach_block (block, impl) {
                    nir_foreach_instr (instr, block) {
                        if (instr->type != nir_instr_type_alu) continue;
                        const auto *alu = nir_instr_as_alu(instr);
                        if (alu->op == nir_op_bf2f) ++bf2f;
                        else if (alu->op == nir_op_f2bf) ++f2bf;
                        else if (alu->op == nir_op_bcsel) ++nan_selects;
                        else if (alu->op == nir_op_iadd) ++rounds;
                    }
                }
            }
            if (bf2f != 4u || f2bf != 0u || nan_selects < 5u || rounds < 5u) {
                std::fprintf(stderr,
                             "FAIL: %s/bf16_convert_kernel expected 4 bf2f and 5 RNE bit-round paths, got bf2f=%u f2bf=%u nan_select=%u add=%u\n",
                             family_name, bf2f, f2bf, nan_selects, rounds);
                ralloc_free(nir);
                return 1;
            }
        }

        if (std::strcmp(kc.name, "texture_feedback") == 0) {
            unsigned reads = 0, samples = 0, plain_half = 0;
            nir_foreach_function_impl (impl, nir) {
                nir_foreach_block (block, impl) {
                    nir_foreach_instr (instr, block) {
                        if (instr->type != nir_instr_type_tex) continue;
                        const auto *tex = nir_instr_as_tex(instr);
                        if (tex->is_sparse && tex->def.num_components == 5 && tex->def.bit_size == 32) {
                            if (tex->op == nir_texop_txf) ++reads;
                            if (tex->op == nir_texop_txl) ++samples;
                        } else if (!tex->is_sparse && tex->def.bit_size == 16)
                            ++plain_half;
                    }
                }
            }
            if (reads != 1 || samples != 2 || plain_half != 1) {
                std::fprintf(stderr, "FAIL: %s texture feedback reads=%u lod branches=%u dense half=%u\n",
                             family_name, reads, samples, plain_half);
                ralloc_free(nir);
                return 1;
            }
        }

        /* An ICB kernel reads texture and sampler descriptors from its full stage table. */
        if (std::strcmp(kc.name, "texture_feedback") == 0) {
            nir_shader *clone = nir_shader_clone(nullptr, nir);
            gm_mesa_cleanup_air_nir(clone);
            gm_aco_compute_compile_options icb;
            icb.family = rad_info.family;
            icb.dynamic_workgroup_size = true;
            icb.enable_inline_buffer_sgprs = true;
            const GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(clone, &rad_info, icb);
            ralloc_free(clone);
            if (!res.ok || !res.uses_stage_table) {
                std::fprintf(stderr, "FAIL: %s ICB texture kernel: %s\n", family_name,
                             res.error.c_str());
                ralloc_free(nir);
                return 1;
            }
        }

        // Verify K$ coherence invariant before Stage Binding Table lowering.
        unsigned ssbo_loads = 0, ubo_loads = 0;
        if (!verify_kcache_coherence_pre_lowering(nir, ssbo_loads, ubo_loads)) {
            std::fprintf(stderr, "FAIL: %s/%s device load_ssbo illegally tagged ACCESS_CAN_REORDER!\n",
                         family_name, kc.name);
            ralloc_free(nir);
            return 1;
        }
        if (kc.expect_ubo && ubo_loads == 0) {
            std::fprintf(stderr, "FAIL: %s/%s expected constant addrspace(2) load_ubo, got 0\n",
                         family_name, kc.name);
            ralloc_free(nir);
            return 1;
        }

        // Mandatory post-AIR cleanup: vars_to_ssa + copy_prop + const_fold + dead_cf + dce
        gm_mesa_cleanup_air_nir(nir);

        // Real Debug nir_validate_shader right after AIR -> NIR + cleanup!
        nir_validate_shader(nir, "test_air_to_aco_e2e: post-air-cleanup");

        // Verify structured loop lowering: genuine nir_loop + zero cfg_pc vars!
        if (kc.expect_loop) {
            const unsigned nloops = count_nir_loops(nir);
            if (nloops == 0) {
                std::fprintf(stderr, "FAIL: %s/%s expected native nir_loop, found 0\n",
                             family_name, kc.name);
                ralloc_free(nir);
                return 1;
            }
            if (has_cfg_pc_var(nir)) {
                std::fprintf(stderr, "FAIL: %s/%s still contains synthetic cfg_pc var after cleanup!\n",
                             family_name, kc.name);
                ralloc_free(nir);
                return 1;
            }
        }

        // Lower Stage Binding Table descriptors -> GFX12 global/scalar loads via s[0:1]
        StageTableComputeArgs args = make_stage_table_args(rad_info);
        if (!gm_mesa_lower_stage_table_descriptors(nir, &args.ac, args.stage_table_va)) {
            std::fprintf(stderr, "FAIL: %s/%s stage table descriptor lowering made no progress\n",
                         family_name, kc.name);
            ralloc_free(nir);
            return 1;
        }

        nir_validate_shader(nir, "test_air_to_aco_e2e: post-stage-table");

        gm_aco_compute_compile_options copts;
        copts.family = family;
        copts.requires_simdgroup_32 = lowered.meta.requires_simdgroup_32;
        copts.record_asm = true;

        gm_aco_compiled_shader compiled =
            gm_mesa_compile_compute_nir(nir, &rad_info, &args.ac, copts);
        ralloc_free(nir);

        if (!compiled.ok) {
            std::fprintf(stderr, "FAIL: %s/%s ACO compile failed: %s\n",
                         family_name, kc.name, compiled.error.c_str());
            return 1;
        }
        if (compiled.wave_size != kc.expected_wave) {
            std::fprintf(stderr, "FAIL: %s/%s wave_size=%u expected=%u\n",
                         family_name, kc.name, compiled.wave_size, kc.expected_wave);
            return 1;
        }
        if (compiled.config.num_vgprs == 0 || compiled.config.num_sgprs == 0 ||
            compiled.config.scratch_bytes_per_wave != 0) {
            std::fprintf(stderr, "FAIL: %s/%s bad ac_shader_config vgpr=%u sgpr=%u scratch=%u\n",
                         family_name, kc.name, compiled.config.num_vgprs,
                         compiled.config.num_sgprs, compiled.config.scratch_bytes_per_wave);
            return 1;
        }
        if (compiled.disasm.find("s_endpgm") == std::string::npos ||
            compiled.disasm.find(kc.expected_isa_substr) == std::string::npos) {
            std::fprintf(stderr, "FAIL: %s/%s disasm missing '%s':\n%s\n",
                         family_name, kc.name, kc.expected_isa_substr, compiled.disasm.c_str());
            return 1;
        }
        if (std::strcmp(kc.name, "struct_align_copy_kernel") == 0) {
            const bool has_byte_rw =
                compiled.disasm.find("global_load_u8") != std::string::npos ||
                compiled.disasm.find("global_load_ubyte") != std::string::npos ||
                compiled.disasm.find("global_store_b8") != std::string::npos ||
                compiled.disasm.find("global_store_byte") != std::string::npos;
            const bool has_wide_rw =
                (compiled.disasm.find("global_load_b128") != std::string::npos ||
                 compiled.disasm.find("global_load_dwordx4") != std::string::npos ||
                 compiled.disasm.find("global_load_b32") != std::string::npos ||
                 compiled.disasm.find("global_load_dword") != std::string::npos) &&
                (compiled.disasm.find("global_store_b128") != std::string::npos ||
                 compiled.disasm.find("global_store_dwordx4") != std::string::npos ||
                 compiled.disasm.find("global_store_b32") != std::string::npos ||
                 compiled.disasm.find("global_store_dword") != std::string::npos);
            if (has_byte_rw || !has_wide_rw) {
                std::fprintf(stderr,
                             "FAIL: %s/struct_align_copy_kernel shattered aligned struct into byte ops:\n%s\n",
                             family_name, compiled.disasm.c_str());
                return 1;
            }
        }
        if (std::strcmp(kc.name, "packed_struct_align1_kernel") == 0) {
            const bool has_byte_load =
                compiled.disasm.find("global_load_u8") != std::string::npos ||
                compiled.disasm.find("global_load_ubyte") != std::string::npos;
            const bool has_byte_store =
                compiled.disasm.find("global_store_b8") != std::string::npos ||
                compiled.disasm.find("global_store_byte") != std::string::npos;
            const bool over_aligned_32 =
                compiled.disasm.find("global_load_b32") != std::string::npos ||
                compiled.disasm.find("global_load_dword") != std::string::npos ||
                compiled.disasm.find("global_store_b32") != std::string::npos ||
                compiled.disasm.find("global_store_dword") != std::string::npos;
            if (!has_byte_load || !has_byte_store || over_aligned_32) {
                std::fprintf(stderr,
                             "FAIL: %s/packed_struct_align1_kernel did not preserve align=1 packed access:\n%s\n",
                             family_name, compiled.disasm.c_str());
                return 1;
            }
        }
        if (std::strcmp(kc.name, "memset_word_kernel") == 0) {
            const bool has_byte_store =
                compiled.disasm.find("global_store_b8") != std::string::npos ||
                compiled.disasm.find("global_store_byte") != std::string::npos;
            const bool has_wide_store =
                compiled.disasm.find("global_store_b128") != std::string::npos ||
                compiled.disasm.find("global_store_dwordx4") != std::string::npos ||
                compiled.disasm.find("global_store_b32") != std::string::npos ||
                compiled.disasm.find("global_store_dword") != std::string::npos;
            if (has_byte_store || !has_wide_store) {
                std::fprintf(stderr,
                             "FAIL: %s/memset_word_kernel emitted byte stores instead of 32/128-bit stores:\n%s\n",
                             family_name, compiled.disasm.c_str());
                return 1;
            }
        }
        if (std::strcmp(kc.name, "atan2_fast_pow_kernel") == 0) {
            unsigned rcp_cnt = 0;
            size_t pos = 0;
            while ((pos = compiled.disasm.find("v_rcp_f32", pos)) != std::string::npos) {
                ++rcp_cnt;
                pos += 9;
            }
            const bool has_trunc = compiled.disasm.find("v_trunc_f32") != std::string::npos;
            if (rcp_cnt != 1u || has_trunc) {
                std::fprintf(stderr,
                             "FAIL: %s/atan2_fast_pow_kernel expected 1 v_rcp_f32 and 0 v_trunc_f32, got rcp=%u trunc=%d:\n%s\n",
                             family_name, rcp_cnt, has_trunc ? 1 : 0, compiled.disasm.c_str());
                return 1;
            }
        }
        if ((std::strcmp(kc.name, "simd_fill_default_width_kernel") == 0 ||
             std::strcmp(kc.name, "simd_fill_u32_kernel") == 0 ||
             std::strcmp(kc.name, "simd_fill_v4f16_kernel") == 0) &&
            compiled.disasm.find("v_mul_hi_u32") != std::string::npos) {
            std::fprintf(stderr,
                         "FAIL: %s/%s retained software integer division for subgroup width:\n%s\n",
                         family_name, kc.name, compiled.disasm.c_str());
            return 1;
        }

        std::printf("PASS [E2E AIR->NIR->ACO %s %s]: wave=%u vgpr=%u sgpr=%u lds=%u scratch=%u "
                    "ssbo_loads=%u ubo_loads=%u code_dw=%zu\n",
                    family_name, kc.name, compiled.wave_size,
                    compiled.config.num_vgprs, compiled.config.num_sgprs,
                    compiled.config.lds_size, compiled.config.scratch_bytes_per_wave,
                    ssbo_loads, ubo_loads, compiled.code.size());
    }
    return 0;
}

static int run_core_intrinsics_for_family(const std::vector<uint8_t> &mtlb_bytes,
                                          enum radeon_family family,
                                          const char *family_name) {
    struct radeon_info rad_info = {};
    nir_shader_compiler_options nir_opts = {};
    if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
        std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(%s)\n", family_name);
        return 1;
    }

    nm::air::MtlbArchive arch;
    std::string err;
    if (!nm::air::parse_mtlb(mtlb_bytes.data(), mtlb_bytes.size(), true, arch, err)) {
        std::fprintf(stderr, "FAIL: parse_mtlb(%s): %s\n", family_name, err.c_str());
        return 1;
    }

    const auto *fn = arch.find_function("core_intrinsics_kernel");
    if (!fn || !fn->has_bitcode) {
        std::fprintf(stderr, "FAIL: %s missing kernel core_intrinsics_kernel in MTLB\n",
                     family_name);
        return 1;
    }

    nm::air::AirModule mod;
    if (!nm::air::parse_air_bitcode(fn->bitcode_ptr, fn->bitcode_size, mod, err)) {
        std::fprintf(stderr, "FAIL: parse_air_bitcode(%s/core_intrinsics_kernel): %s\n",
                     family_name, err.c_str());
        return 1;
    }
    if (!nm::air::parse_air_metadata(mod, err)) {
        std::fprintf(stderr, "FAIL: parse_air_metadata(%s/core_intrinsics_kernel): %s\n",
                     family_name, err.c_str());
        return 1;
    }

    const nm::air::AirEntryPointMeta *entry = nullptr;
    for (const auto &e : mod.entries) {
        if (e.func_name == "core_intrinsics_kernel") {
            entry = &e;
            break;
        }
    }
    if (!entry) {
        std::fprintf(stderr, "FAIL: %s missing AirEntryPointMeta for core_intrinsics_kernel\n",
                     family_name);
        return 1;
    }

    nm::air::NmAirCompilerOptions comp_opts = gm_mesa_make_amd_air_compiler_options(nullptr);
    comp_opts.nir_options = &nir_opts;
    comp_opts.max_shared_memory_bytes = 65536u;
    comp_opts.default_wave_size = 64u;
    comp_opts.simdgroup_wave_size = 32u;

    nm::air::NmAirLoweringOptions lopts;
    lopts.bindless = true;
    lopts.allow_fp16 = true;
    nm::air::NmAirNirOutput lowered = nm::air::lower_air_to_nir(comp_opts, mod, *entry, lopts);
    if (lowered.status != nm::air::NM_AIR_OK || !lowered.nir) {
        std::fprintf(stderr, "FAIL: lower_air_to_nir(%s/core_intrinsics_kernel): status=%d err=%s\n",
                     family_name, static_cast<int>(lowered.status),
                     lowered.error_detail.c_str());
        return 1;
    }

    nir_shader *nir = lowered.nir;
    gm_mesa_cleanup_air_nir(nir);
    nir_validate_shader(nir, "test_air_to_aco_e2e: core_intrinsics post-air-cleanup");

    StageTableComputeArgs args = make_stage_table_args(rad_info);
    if (!gm_mesa_lower_stage_table_descriptors(nir, &args.ac, args.stage_table_va)) {
        std::fprintf(stderr, "FAIL: %s/core_intrinsics_kernel stage table descriptor lowering made no progress\n",
                     family_name);
        ralloc_free(nir);
        return 1;
    }
    nir_validate_shader(nir, "test_air_to_aco_e2e: core_intrinsics post-stage-table");

    gm_aco_compute_compile_options copts;
    copts.family = family;
    copts.requires_simdgroup_32 = lowered.meta.requires_simdgroup_32;
    copts.record_asm = true;

    gm_aco_compiled_shader compiled =
        gm_mesa_compile_compute_nir(nir, &rad_info, &args.ac, copts);
    ralloc_free(nir);

    if (!compiled.ok) {
        std::fprintf(stderr, "FAIL: %s/core_intrinsics_kernel ACO compile failed: %s\n",
                     family_name, compiled.error.c_str());
        return 1;
    }
    if (compiled.code.empty()) {
        std::fprintf(stderr, "FAIL: %s/core_intrinsics_kernel emitted empty ACO code\n",
                     family_name);
        return 1;
    }

    const std::string &dasm = compiled.disasm;
    const bool has_endpgm = dasm.find("s_endpgm") != std::string::npos;
    const bool has_mul_hi = dasm.find("mul_hi") != std::string::npos;
    const bool has_cmpswap = dasm.find("cmpswap") != std::string::npos;
    const bool has_log = dasm.find("log") != std::string::npos;
    const bool has_sqrt = dasm.find("sqrt") != std::string::npos;
    const bool has_permlane = dasm.find("permlane") != std::string::npos;
    const bool has_bpermute = dasm.find("bpermute") != std::string::npos;
    const bool has_shuffle = dasm.find("shuffle") != std::string::npos;
    const bool has_quad_swizzle = has_permlane || has_bpermute || has_shuffle;

    std::printf("PASS [CORE_INTRINSICS AIR->NIR->ACO %s]: wave=%u vgpr=%u sgpr=%u lds=%u scratch=%u "
                "code_dw=%zu endpgm=%d mul_hi=%d cmpswap=%d log=%d sqrt=%d permlane=%d "
                "bpermute=%d shuffle=%d quad_swizzle=%d\n",
                family_name, compiled.wave_size, compiled.config.num_vgprs,
                compiled.config.num_sgprs, compiled.config.lds_size,
                compiled.config.scratch_bytes_per_wave, compiled.code.size(),
                has_endpgm ? 1 : 0, has_mul_hi ? 1 : 0, has_cmpswap ? 1 : 0,
                has_log ? 1 : 0, has_sqrt ? 1 : 0, has_permlane ? 1 : 0,
                has_bpermute ? 1 : 0, has_shuffle ? 1 : 0, has_quad_swizzle ? 1 : 0);

    if (!has_endpgm || !has_mul_hi || !has_cmpswap || !has_quad_swizzle) {
        std::fprintf(stderr,
                     "FAIL: %s/core_intrinsics_kernel disasm missing required mnemonic(s): "
                     "endpgm=%d mul_hi=%d cmpswap=%d quad_swizzle=%d\n%s\n",
                     family_name, has_endpgm ? 1 : 0, has_mul_hi ? 1 : 0,
                     has_cmpswap ? 1 : 0, has_quad_swizzle ? 1 : 0, dasm.c_str());
        return 1;
    }
    return 0;
}

// Test 2: Cooperative Matrix / GFX12 WMMA Offline Codegen Proof (FP16 & BF16 16x16x16)
struct WmmaComputeArgs {
    struct ac_shader_args ac = {};
    struct ac_arg a_va = {};
    struct ac_arg b_va = {};
    struct ac_arg c_va = {};
    struct ac_arg d_va = {};
};

static WmmaComputeArgs make_wmma_args(const struct radeon_info &rad_info) {
    WmmaComputeArgs out;
    ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.a_va);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.b_va);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.c_va);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.d_va);
    if (rad_info.compiler_info.local_invocation_ids_packed) {
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_ids_packed);
    } else {
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_x);
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_y);
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_z);
    }
    return out;
}

static nir_shader *build_wmma_16x16x16_nir(const nir_shader_compiler_options *nir_opts,
                                           const WmmaComputeArgs &args,
                                           enum glsl_base_type ab_elem_type,
                                           const char *shader_name) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts, "%s", shader_name);
    b.shader->info.workgroup_size[0] = 32;
    b.shader->info.workgroup_size[1] = 1;
    b.shader->info.workgroup_size[2] = 1;
    b.shader->info.cs.has_cooperative_matrix = true;

    struct glsl_cmat_description desc_a = {};
    desc_a.element_type = ab_elem_type;
    desc_a.scope = SCOPE_SUBGROUP;
    desc_a.rows = 16;
    desc_a.cols = 16;
    desc_a.use = GLSL_CMAT_USE_A;

    struct glsl_cmat_description desc_b = {};
    desc_b.element_type = ab_elem_type;
    desc_b.scope = SCOPE_SUBGROUP;
    desc_b.rows = 16;
    desc_b.cols = 16;
    desc_b.use = GLSL_CMAT_USE_B;

    struct glsl_cmat_description desc_cd = {};
    desc_cd.element_type = GLSL_TYPE_FLOAT;
    desc_cd.scope = SCOPE_SUBGROUP;
    desc_cd.rows = 16;
    desc_cd.cols = 16;
    desc_cd.use = GLSL_CMAT_USE_ACCUMULATOR;

    nir_variable *var_a = nir_local_variable_create(b.impl, glsl_cmat_type(&desc_a), "mat_a");
    nir_variable *var_b = nir_local_variable_create(b.impl, glsl_cmat_type(&desc_b), "mat_b");
    nir_variable *var_c = nir_local_variable_create(b.impl, glsl_cmat_type(&desc_cd), "mat_c");
    nir_variable *var_d = nir_local_variable_create(b.impl, glsl_cmat_type(&desc_cd), "mat_d");

    nir_deref_instr *deref_a = nir_build_deref_var(&b, var_a);
    nir_deref_instr *deref_b = nir_build_deref_var(&b, var_b);
    nir_deref_instr *deref_c = nir_build_deref_var(&b, var_c);
    nir_deref_instr *deref_d = nir_build_deref_var(&b, var_d);

    nir_def *va_a = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &args.ac, args.a_va));
    nir_def *va_b = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &args.ac, args.b_va));
    nir_def *va_c = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &args.ac, args.c_va));
    nir_def *va_d = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &args.ac, args.d_va));

    const struct glsl_type *ab_scalar_t = glsl_scalar_type(ab_elem_type);
    const struct glsl_type *f32_scalar_t = glsl_float_type();

    nir_deref_instr *ptr_a = nir_build_deref_cast(&b, va_a, nir_var_mem_global, ab_scalar_t, 2);
    nir_deref_instr *ptr_b = nir_build_deref_cast(&b, va_b, nir_var_mem_global, ab_scalar_t, 2);
    nir_deref_instr *ptr_c = nir_build_deref_cast(&b, va_c, nir_var_mem_global, f32_scalar_t, 4);
    nir_deref_instr *ptr_d = nir_build_deref_cast(&b, va_d, nir_var_mem_global, f32_scalar_t, 4);

    nir_def *stride = nir_imm_int(&b, 16);
    nir_cmat_load(&b, &deref_a->def, &ptr_a->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
    nir_cmat_load(&b, &deref_b->def, &ptr_b->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
    nir_cmat_load(&b, &deref_c->def, &ptr_c->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

    nir_cmat_muladd(&b, &deref_d->def, &deref_a->def, &deref_b->def, &deref_c->def,
                    .saturate = false, .cmat_signed_mask = static_cast<nir_cmat_signed>(0));

    nir_cmat_store(&b, &ptr_d->def, &deref_d->def, stride,
                   .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

    return b.shader;
}

static int run_wmma_proof_for_family(enum radeon_family family, const char *family_name) {
    struct radeon_info rad_info = {};
    nir_shader_compiler_options nir_opts = {};
    if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
        std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(%s)\n", family_name);
        return 1;
    }

    WmmaComputeArgs args = make_wmma_args(rad_info);

    struct WmmaCase {
        const char *label;
        enum glsl_base_type elem_type;
        const char *expected_mnemonic;
    };
    const WmmaCase cases[] = {
        {"wmma_f16_16x16x16", GLSL_TYPE_FLOAT16, "v_wmma_f32_16x16x16_f16"},
        {"wmma_bf16_16x16x16", GLSL_TYPE_BFLOAT16, "v_wmma_f32_16x16x16_bf16"},
    };

    for (const auto &wc : cases) {
        nir_shader *nir = build_wmma_16x16x16_nir(&nir_opts, args, wc.elem_type, wc.label);
        gm_aco_compute_compile_options copts;
        copts.family = family;
        copts.requires_simdgroup_32 = true;
        copts.record_asm = true;

        gm_aco_compiled_shader compiled =
            gm_mesa_compile_compute_nir(nir, &rad_info, &args.ac, copts);
        ralloc_free(nir);

        if (!compiled.ok) {
            std::fprintf(stderr, "FAIL: %s/%s compile failed: %s\n",
                         family_name, wc.label, compiled.error.c_str());
            return 1;
        }
        if (compiled.wave_size != 32u) {
            std::fprintf(stderr, "FAIL: %s/%s expected wave_size=32, got %u\n",
                         family_name, wc.label, compiled.wave_size);
            return 1;
        }
        if (compiled.config.scratch_bytes_per_wave != 0) {
            std::fprintf(stderr, "FAIL: %s/%s unexpected scratch=%u\n",
                         family_name, wc.label, compiled.config.scratch_bytes_per_wave);
            return 1;
        }
        if (compiled.disasm.find(wc.expected_mnemonic) == std::string::npos) {
            std::fprintf(stderr, "FAIL: %s/%s disasm missing '%s':\n%s\n",
                         family_name, wc.label, wc.expected_mnemonic, compiled.disasm.c_str());
            return 1;
        }

        std::printf("PASS [WMMA %s %s]: mnemonic=%s wave=%u vgpr=%u sgpr=%u scratch=%u code_dw=%zu\n",
                    family_name, wc.label, wc.expected_mnemonic,
                    compiled.wave_size, compiled.config.num_vgprs,
                    compiled.config.num_sgprs, compiled.config.scratch_bytes_per_wave,
                    compiled.code.size());
    }
    return 0;
}

static int run_gfx12_compute_opt_checks_for_family(enum radeon_family family, const char *family_name) {
    struct radeon_info rad_info = {};
    nir_shader_compiler_options nir_opts = {};
    if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
        std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(%s)\n", family_name);
        return 1;
    }

    auto make_res = [](nir_builder &b, uint32_t slot) -> nir_def * {
        return nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, static_cast<int>(slot)),
                                         .desc_set = 0, .binding = slot);
    };
    auto set_env = [](const char *k, const char *v) {
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    };

    // 1. 2D partial_threadgroups preserves [16,16,1] shape with zero 32-bit udiv/umod;
    //    kill-switch GARNET_PARTIAL_TG_1D_TILES=1 restores [256,1,1] grid tiles.
    {
        auto build_2d_copy_nir = [&]() -> nir_shader * {
            nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "copy_2d_partial");
            b.shader->info.internal = false;
            b.shader->info.workgroup_size[0] = 16;
            b.shader->info.workgroup_size[1] = 16;
            b.shader->info.workgroup_size[2] = 1;
            nir_def *gid = nir_load_global_invocation_id(&b, 32);
            nir_def *gx = nir_channel(&b, gid, 0);
            nir_def *gy = nir_channel(&b, gid, 1);
            nir_def *idx = nir_iadd(&b, nir_ishl_imm(&b, gy, 10), gx);
            nir_def *off = nir_ishl_imm(&b, idx, 2);
            nir_def *src = make_res(b, 0u);
            nir_def *dst = make_res(b, 1u);
            nir_def *v = nir_load_ssbo(&b, 1, 32, src, off, .align_mul = 4);
            nir_store_ssbo(&b, v, dst, off, .write_mask = 1, .align_mul = 4);
            return b.shader;
        };

        set_env("GARNET_PARTIAL_TG_1D_TILES", nullptr);
        nir_shader *nir = build_2d_copy_nir();
        gm_aco_compute_compile_options copts;
        copts.family = family;
        copts.partial_threadgroups = true;
        copts.enable_inline_buffer_sgprs = true;
        copts.record_asm = true;
        gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
        ralloc_free(nir);
        const bool has_div = (res.disasm.find("v_rcp_f32") != std::string::npos ||
                              res.disasm.find("v_cvt_f32_u32") != std::string::npos);
        if (!res.ok || !res.has_partial_tg_guard || res.uses_grid_tiles ||
            res.lowered_workgroup_size[0] != 16u || res.lowered_workgroup_size[1] != 16u ||
            res.lowered_workgroup_size[2] != 1u || res.config.scratch_bytes_per_wave != 0u ||
            res.disasm.find("s_cbranch") == std::string::npos || has_div) {
            std::fprintf(stderr,
                         "FAIL: %s 2D partial_tg: ok=%d guard=%d tiles=%d wg=[%u,%u,%u] div=%d err=%s\n%s\n",
                         family_name, res.ok, res.has_partial_tg_guard, res.uses_grid_tiles,
                         res.lowered_workgroup_size[0], res.lowered_workgroup_size[1],
                         res.lowered_workgroup_size[2], has_div, res.error.c_str(), res.disasm.c_str());
            return 1;
        }

        // Verify kill-switch GARNET_PARTIAL_TG_1D_TILES=1 restores 1D grid tiles.
        set_env("GARNET_PARTIAL_TG_1D_TILES", "1");
        nir_shader *nir_1d = build_2d_copy_nir();
        gm_aco_compiled_shader res_1d = gm_mesa_compile_compute_nir_gfx12(nir_1d, &rad_info, copts);
        ralloc_free(nir_1d);
        set_env("GARNET_PARTIAL_TG_1D_TILES", nullptr);
        if (!res_1d.ok || !res_1d.uses_grid_tiles ||
            res_1d.lowered_workgroup_size[0] != 256u || res_1d.lowered_workgroup_size[1] != 1u) {
            std::fprintf(stderr, "FAIL: %s 2D partial_tg 1D kill-switch failed\n", family_name);
            return 1;
        }
        // Tiny <32-thread 2D workgroups (4x4=16) pack into [256,1,1] grid tiles instead of half-empty waves.
        nir_shader *nir_4x4 = build_2d_copy_nir();
        nir_4x4->info.workgroup_size[0] = 4;
        nir_4x4->info.workgroup_size[1] = 4;
        gm_aco_compiled_shader res_4x4 = gm_mesa_compile_compute_nir_gfx12(nir_4x4, &rad_info, copts);
        ralloc_free(nir_4x4);
        if (!res_4x4.ok || !res_4x4.uses_grid_tiles || res_4x4.lowered_workgroup_size[0] != 256u) {
            std::fprintf(stderr, "FAIL: %s tiny 4x4 partial_tg should pack into 1D grid tiles\n", family_name);
            return 1;
        }
        std::printf("PASS [%s 2D partial_tg preserve]: wg=[16,16,1] tiles=0 div=0 code_dw=%zu (1D kill-switch code_dw=%zu, 4x4 tiles=1)\n",
                    family_name, res.code.size(), res_1d.code.size());
    }

    // 2. GFX12 private-stack policy:
    //    - >256B..512B arrays that would spill to VRAM scratch promote to LDS (zero scratch, WGP mode).
    //    - <=256B arrays stay in 0-LDS VGPRs (avoiding occupancy collapse & ds_load latency).
    //    - Constant-trip-count private array loops unroll BEFORE wave-size selection (Wave64, 0 LDS).
    {
        auto build_priv_stack_nir = [&](unsigned arr_elems, bool const_trip) -> nir_shader * {
            nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "priv_stack_lds");
            b.shader->info.internal = false;
            b.shader->info.workgroup_size[0] = 64;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
            nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
            nir_def *src = make_res(b, 0u);
            nir_def *dst = make_res(b, 1u);
            nir_variable *arr = nir_local_variable_create(
                b.impl, glsl_array_type(glsl_float_type(), arr_elems, 4), "hist");
            nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
            nir_variable *i_var = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
            nir_def *n = const_trip
                             ? nir_imm_int(&b, static_cast<int>(arr_elems))
                             : nir_umin(&b, nir_load_ssbo(&b, 1, 32, src, nir_imm_int(&b, 0), .align_mul = 4),
                                        nir_imm_int(&b, static_cast<int>(arr_elems)));
            nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
            nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);

            nir_loop *loop = nir_push_loop(&b);
            nir_def *iv = nir_load_var(&b, i_var);
            nir_if *brk = nir_push_if(&b, nir_uge(&b, iv, n));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, brk);
            nir_deref_instr *d = nir_build_deref_array(&b, nir_build_deref_var(&b, arr), iv);
            nir_def *val = nir_u2f32(&b, nir_iadd(&b, gid, iv));
            nir_store_deref(&b, d, val, 1);
            nir_def *ridx = const_trip
                                ? iv
                                : nir_iand_imm(&b, nir_ixor(&b, iv, gid), static_cast<int>(arr_elems > 32 ? 63 : 31));
            nir_deref_instr *rd = nir_build_deref_array(&b, nir_build_deref_var(&b, arr), ridx);
            nir_def *lv = nir_load_deref(&b, rd);
            nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var), lv), 1);
            nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 1);
            nir_pop_loop(&b, loop);

            nir_store_ssbo(&b, nir_load_var(&b, acc_var), dst, nir_ishl_imm(&b, gid, 2),
                           .write_mask = 1, .align_mul = 4);
            return b.shader;
        };

        set_env("GARNET_GFX12_CS_PRIVATE_STACK_OPT", nullptr);
        nir_shader *nir = build_priv_stack_nir(72u, false);
        gm_aco_compute_compile_options copts;
        copts.family = family;
        copts.gfx12_cs_private_stack_opt = true;
        copts.gfx12_cs_divergent_wave32 = true;
        copts.enable_inline_buffer_sgprs = true;
        copts.record_asm = true;
        gm_aco_compiled_shader res_lds = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
        ralloc_free(nir);

        const bool has_lds_ops = (res_lds.disasm.find("ds_load_") != std::string::npos ||
                                  res_lds.disasm.find("ds_read_") != std::string::npos);
        const bool has_scratch_ops = (res_lds.disasm.find("scratch_load_") != std::string::npos ||
                                      res_lds.disasm.find("scratch_store_") != std::string::npos);
        if (!res_lds.ok || res_lds.config.scratch_bytes_per_wave != 0u ||
            res_lds.config.lds_size == 0u || !has_lds_ops || has_scratch_ops || !res_lds.config.wgp_mode) {
            std::fprintf(stderr,
                         "FAIL: %s private-stack LDS promote: ok=%d scratch=%u lds=%u ds=%d scr_op=%d wgp=%d err=%s\n%s\n",
                         family_name, res_lds.ok, res_lds.config.scratch_bytes_per_wave,
                         res_lds.config.lds_size, has_lds_ops, has_scratch_ops, res_lds.config.wgp_mode,
                         res_lds.error.c_str(), res_lds.disasm.c_str());
            return 1;
        }

        // <=256B (128B) indirect array MUST stay in 0-LDS VGPRs under default policy (no occupancy collapse).
        nir_shader *nir_small = build_priv_stack_nir(32u, false);
        gm_aco_compiled_shader res_small = gm_mesa_compile_compute_nir_gfx12(nir_small, &rad_info, copts);
        ralloc_free(nir_small);
        if (!res_small.ok || res_small.config.lds_size != 0u ||
            res_small.config.scratch_bytes_per_wave != 0u || res_small.wave_size != 64u) {
            std::fprintf(stderr,
                         "FAIL: %s 128B private array should stay 0-LDS Wave64 VGPR: ok=%d lds=%u scratch=%u wave=%u\n",
                         family_name, res_small.ok, res_small.config.lds_size,
                         res_small.config.scratch_bytes_per_wave, res_small.wave_size);
            return 1;
        }

        // Constant-trip-count 128B loop unrolls BEFORE wave-size selection -> Wave64, 0 LDS, 0 scratch.
        nir_shader *nir_unroll = build_priv_stack_nir(32u, true);
        gm_aco_compiled_shader res_unroll = gm_mesa_compile_compute_nir_gfx12(nir_unroll, &rad_info, copts);
        ralloc_free(nir_unroll);
        if (!res_unroll.ok || res_unroll.config.lds_size != 0u ||
            res_unroll.config.scratch_bytes_per_wave != 0u || res_unroll.wave_size != 64u) {
            std::fprintf(stderr,
                         "FAIL: %s const-trip 128B loop should unroll pre-wave-select to Wave64 0-LDS: ok=%d lds=%u scratch=%u wave=%u\n",
                         family_name, res_unroll.ok, res_unroll.config.lds_size,
                         res_unroll.config.scratch_bytes_per_wave, res_unroll.wave_size);
            return 1;
        }

        // Kill-switch test: gfx12_cs_private_stack_opt=false falls back to scratch.
        copts.gfx12_cs_private_stack_opt = false;
        nir_shader *nir_scr = build_priv_stack_nir(72u, false);
        gm_aco_compiled_shader res_scr = gm_mesa_compile_compute_nir_gfx12(nir_scr, &rad_info, copts);
        ralloc_free(nir_scr);
        if (!res_scr.ok || res_scr.config.scratch_bytes_per_wave == 0u) {
            std::fprintf(stderr, "FAIL: %s private-stack scratch fallback failed: ok=%d scratch=%u\n",
                         family_name, res_scr.ok, res_scr.config.scratch_bytes_per_wave);
            return 1;
        }
        std::printf("PASS [%s private-stack policy]: 288B scratch %u -> 0 B (lds=%u B, wave=%u, wgp=1); 128B VGPR (lds=0, wave=%u); unroll wave=%u\n",
                    family_name, res_scr.config.scratch_bytes_per_wave,
                    res_lds.config.lds_size, res_lds.wave_size,
                    res_small.wave_size, res_unroll.wave_size);
    }

    // 3. Loopless algebraic + load/store vectorization (4 scalar loads -> b128) + FMA reassociation.
    {
        nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "vec4_fma_reassoc");
        b.shader->info.internal = false;
        b.shader->info.workgroup_size[0] = 64;
        b.shader->info.workgroup_size[1] = 1;
        b.shader->info.workgroup_size[2] = 1;
        nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
        nir_def *src = make_res(b, 0u);
        nir_def *dst = make_res(b, 1u);
        nir_def *base_elem = nir_ishl_imm(&b, gid, 2);
        nir_def *v[4];
        for (int i = 0; i < 4; ++i) {
            nir_def *off = nir_ishl_imm(&b, nir_iadd_imm(&b, base_elem, i), 2);
            v[i] = nir_load_ssbo(&b, 1, 32, src, off, .align_mul = 16, .align_offset = static_cast<unsigned>(i * 4));
        }
        nir_def *p0 = nir_fmul(&b, v[0], v[1]);
        nir_def *p1 = nir_fmul(&b, v[2], v[3]);
        nir_def *sum = nir_fadd(&b, nir_fadd(&b, p0, p1), nir_imm_float(&b, 1.0f));
        nir_store_ssbo(&b, sum, dst, nir_ishl_imm(&b, gid, 2), .write_mask = 1, .align_mul = 4);

        gm_aco_compute_compile_options copts;
        copts.family = family;
        copts.enable_inline_buffer_sgprs = true;
        copts.record_asm = true;
        gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
        ralloc_free(b.shader);
        const bool has_b128 = (res.disasm.find("global_load_b128") != std::string::npos ||
                               res.disasm.find("global_load_dwordx4") != std::string::npos);
        const bool has_fma = (res.disasm.find("v_fma") != std::string::npos ||
                              res.disasm.find("v_fmac") != std::string::npos);
        if (!res.ok || !has_b128 || !has_fma) {
            std::fprintf(stderr, "FAIL: %s vec4_fma_reassoc: ok=%d b128=%d fma=%d err=%s\n%s\n",
                         family_name, res.ok, has_b128, has_fma, res.error.c_str(), res.disasm.c_str());
            return 1;
        }
        std::printf("PASS [%s loopless vec4 + FMA reassoc]: b128=1 fma=1 code_dw=%zu\n",
                    family_name, res.code.size());
    }

    // 4. Sound AIR device const RO K$ reordering (cfg_ro_direct) vs aliased write-before-read,
    //    and RO read_write texture staying on L0-cached txf vs RW texture keeping ACCESS_COHERENT.
    {
        auto build_air_dev_ro_mod = [](bool write_before_read) -> nm::air::AirModule {
            nm::air::AirModule mod;
            nm::air::AirType t_void; t_void.kind = nm::air::TypeKind::Void;         // 0
            nm::air::AirType t_i32;  t_i32.kind = nm::air::TypeKind::Integer; t_i32.bit_width = 32; // 1
            nm::air::AirType t_f32;  t_f32.kind = nm::air::TypeKind::Float;         // 2
            nm::air::AirType t_p1f;  t_p1f.kind = nm::air::TypeKind::Pointer; t_p1f.elem_type = 2; t_p1f.addr_space = 1; // 3
            nm::air::AirType t_fn;   t_fn.kind = nm::air::TypeKind::Function; t_fn.elem_type = 0; t_fn.fields = {3, 3, 1}; // 4
            mod.types = {t_void, t_i32, t_f32, t_p1f, t_fn};

            auto add_const = [&](nm::air::AirConstant c) -> uint32_t {
                uint32_t id = static_cast<uint32_t>(mod.values.size());
                uint32_t idx = static_cast<uint32_t>(mod.constants.size());
                mod.values.push_back({c.kind, c.type_id, idx});
                mod.constants.push_back(std::move(c));
                return id;
            };
            mod.values.push_back({nm::air::ValueKind::Invalid, 0u, 0u}); // 0 unused
            const uint32_t c_zero_i32 = add_const({nm::air::ValueKind::ConstInt, 1u, 0u});
            const uint32_t c_one_f32 = add_const({nm::air::ValueKind::ConstFloat, 2u, 0x3F800000u});

            nm::air::AirFunction fn;
            fn.name = write_before_read ? "dev_alias_w_before_r" : "dev_cfg_ro_uniform";
            fn.func_type_id = 4u;
            fn.value_id = static_cast<uint32_t>(mod.values.size());
            mod.values.push_back({nm::air::ValueKind::Function, 4u, 0u});
            fn.is_declaration = false;
            fn.local_value_base = static_cast<uint32_t>(mod.values.size());

            auto add_arg = [&](uint32_t tid, uint32_t arg_i) -> uint32_t {
                const uint32_t id = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
                fn.local_values.push_back({nm::air::ValueKind::Argument, tid, arg_i});
                fn.arg_value_ids.push_back(id);
                fn.arg_type_ids.push_back(tid);
                return id;
            };
            const uint32_t arg_src = add_arg(3u, 0u);
            const uint32_t arg_dst = add_arg(3u, 1u);
            const uint32_t arg_tid = add_arg(1u, 2u);

            nm::air::AirBasicBlock bb;
            auto emit_inst = [&](nm::air::AirInst inst, bool has_val) -> uint32_t {
                uint32_t id = 0u;
                const uint32_t ii = static_cast<uint32_t>(bb.insts.size());
                if (has_val) {
                    id = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
                    const uint32_t loc_idx = static_cast<uint32_t>(fn.inst_locs.size());
                    fn.inst_locs.push_back({0u, ii});
                    fn.local_values.push_back({nm::air::ValueKind::Instruction, inst.type_id, loc_idx});
                    inst.value_id = id;
                }
                bb.insts.push_back(std::move(inst));
                return id;
            };

            nm::air::AirInst gep_dst;
            gep_dst.kind = nm::air::InstKind::Gep;
            gep_dst.type_id = 3u;
            gep_dst.aux_type_id = 2u;
            gep_dst.operands = {arg_dst, arg_tid};
            const uint32_t gep_dst_id = emit_inst(std::move(gep_dst), true);

            if (write_before_read) {
                nm::air::AirInst st0;
                st0.kind = nm::air::InstKind::Store;
                st0.type_id = 0u;
                st0.alignment = 4u;
                st0.operands = {gep_dst_id, c_one_f32};
                emit_inst(std::move(st0), false);
            }

            nm::air::AirInst gep_src;
            gep_src.kind = nm::air::InstKind::Gep;
            gep_src.type_id = 3u;
            gep_src.aux_type_id = 2u;
            gep_src.operands = {arg_src, c_zero_i32};
            const uint32_t gep_src_id = emit_inst(std::move(gep_src), true);

            nm::air::AirInst ld_src;
            ld_src.kind = nm::air::InstKind::Load;
            ld_src.type_id = 2u;
            ld_src.alignment = 4u;
            ld_src.operands = {gep_src_id};
            const uint32_t ld_src_id = emit_inst(std::move(ld_src), true);

            nm::air::AirInst add_v;
            add_v.kind = nm::air::InstKind::BinOp;
            add_v.opcode = 0u; // fadd
            add_v.type_id = 2u;
            add_v.operands = {ld_src_id, c_one_f32};
            const uint32_t add_v_id = emit_inst(std::move(add_v), true);

            nm::air::AirInst st_out;
            st_out.kind = nm::air::InstKind::Store;
            st_out.type_id = 0u;
            st_out.alignment = 4u;
            st_out.operands = {gep_dst_id, add_v_id};
            emit_inst(std::move(st_out), false);

            nm::air::AirInst ret_i;
            ret_i.kind = nm::air::InstKind::Ret;
            ret_i.type_id = 0u;
            emit_inst(std::move(ret_i), false);

            fn.blocks.push_back(std::move(bb));
            mod.functions.push_back(std::move(fn));

            nm::air::AirEntryPointMeta ep;
            ep.stage = nm::air::AirStage::Compute;
            ep.func_val_id = mod.functions[0].value_id;
            ep.func_name = mod.functions[0].name;
            nm::air::AirArgMeta a0; a0.arg_index = 0; a0.kind = nm::air::AirArgKind::Buffer; a0.location_index = 0; a0.has_location_index = true; a0.address_space = 1; a0.access = 1;
            nm::air::AirArgMeta a1; a1.arg_index = 1; a1.kind = nm::air::AirArgKind::Buffer; a1.location_index = 1; a1.has_location_index = true; a1.address_space = 1; a1.access = 2;
            nm::air::AirArgMeta a2; a2.arg_index = 2; a2.kind = nm::air::AirArgKind::ThreadPosInGrid;
            ep.inputs = {a0, a1, a2};
            mod.entries.push_back(std::move(ep));
            return mod;
        };

        auto compile_air_mod = [&](nm::air::AirModule &mod, gm_aco_compiled_shader &out) -> bool {
            nm::air::NmAirCompilerOptions air_copts = gm_mesa_make_amd_air_compiler_options(nullptr);
            air_copts.nir_options = &nir_opts;
            nm::air::NmAirLoweringOptions low_opts;
            low_opts.bindless = true;
            low_opts.local_size_override[0] = 64u;
            low_opts.local_size_override[1] = 1u;
            low_opts.local_size_override[2] = 1u;
            nm::air::NmAirNirOutput nout = nm::air::lower_air_to_nir(air_copts, mod, mod.entries[0], low_opts);
            if (nout.status != nm::air::NM_AIR_OK || !nout.nir) return false;
            gm_aco_compute_compile_options copts;
            copts.family = family;
            copts.enable_inline_buffer_sgprs = true;
            copts.record_asm = true;
            out = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, copts);
            ralloc_free(nout.nir);
            return out.ok;
        };

        set_env("NM_AIR_NO_DIR_RO", nullptr);
        nm::air::AirModule m_ro = build_air_dev_ro_mod(false);
        gm_aco_compiled_shader r_ro;
        if (!compile_air_mod(m_ro, r_ro) || r_ro.disasm.find("s_load_") == std::string::npos) {
            std::fprintf(stderr, "FAIL: %s cfg_ro_direct device const did not promote uniform load to s_load\n%s\n",
                         family_name, r_ro.disasm.c_str());
            return 1;
        }

        // Write-before-read in same block must stay VMEM (no s_load on potentially aliased slot).
        nm::air::AirModule m_alias = build_air_dev_ro_mod(true);
        gm_aco_compiled_shader r_alias;
        if (!compile_air_mod(m_alias, r_alias) ||
            r_alias.disasm.find("s_load_") != std::string::npos ||
            (r_alias.disasm.find("global_load_b32") == std::string::npos &&
             r_alias.disasm.find("global_load_dword") == std::string::npos)) {
            std::fprintf(stderr, "FAIL: %s write-before-read device load must stay VMEM\n%s\n",
                         family_name, r_alias.disasm.c_str());
            return 1;
        }

        // Kill-switch NM_AIR_NO_DIR_RO=1 keeps cfg_ro_direct on VMEM.
        set_env("NM_AIR_NO_DIR_RO", "1");
        gm_aco_compiled_shader r_kill;
        const bool kill_ok = compile_air_mod(m_ro, r_kill);
        set_env("NM_AIR_NO_DIR_RO", nullptr);
        if (!kill_ok || r_kill.disasm.find("s_load_") != std::string::npos) {
            std::fprintf(stderr, "FAIL: %s NM_AIR_NO_DIR_RO=1 kill-switch failed\n%s\n",
                         family_name, r_kill.disasm.c_str());
            return 1;
        }
        std::printf("PASS [%s AIR cfg_ro_direct]: ro=s_load alias=global_load kill_switch=global_load\n",
                    family_name);
    }

    // 5. AIR read_write texture in read-only shader lowers to L0-cached txf (no ACCESS_COHERENT),
    //    while shader that writes textures retains ACCESS_COHERENT bindless_image_load.
    {
        auto build_rw_tex_mod = [](bool include_write) -> nm::air::AirModule {
            nm::air::AirModule mod;
            nm::air::AirType t_void;   t_void.kind = nm::air::TypeKind::Void;         // 0
            nm::air::AirType t_i32;    t_i32.kind = nm::air::TypeKind::Integer; t_i32.bit_width = 32; // 1
            nm::air::AirType t_f32;    t_f32.kind = nm::air::TypeKind::Float;         // 2
            nm::air::AirType t_v2i32;  t_v2i32.kind = nm::air::TypeKind::Vector; t_v2i32.elem_type = 1; t_v2i32.count = 2; // 3
            nm::air::AirType t_v4f32;  t_v4f32.kind = nm::air::TypeKind::Vector; t_v4f32.elem_type = 2; t_v4f32.count = 4; // 4
            nm::air::AirType t_tex_op; t_tex_op.kind = nm::air::TypeKind::Opaque; t_tex_op.name = "struct._texture_2d_t"; // 5
            nm::air::AirType t_ptex;   t_ptex.kind = nm::air::TypeKind::Pointer; t_ptex.elem_type = 5; t_ptex.addr_space = 1; // 6
            nm::air::AirType t_p1f;    t_p1f.kind = nm::air::TypeKind::Pointer; t_p1f.elem_type = 4; t_p1f.addr_space = 1; // 7
            nm::air::AirType t_fn;     t_fn.kind = nm::air::TypeKind::Function; t_fn.elem_type = 0; t_fn.fields = {6, 7, 3}; // 8
            nm::air::AirType t_rd_fn;  t_rd_fn.kind = nm::air::TypeKind::Function; t_rd_fn.elem_type = 4; t_rd_fn.fields = {6, 3, 1}; // 9
            nm::air::AirType t_wr_fn;  t_wr_fn.kind = nm::air::TypeKind::Function; t_wr_fn.elem_type = 0; t_wr_fn.fields = {6, 3, 4, 1}; // 10
            mod.types = {t_void, t_i32, t_f32, t_v2i32, t_v4f32, t_tex_op, t_ptex, t_p1f, t_fn, t_rd_fn, t_wr_fn};

            mod.values.push_back({nm::air::ValueKind::Invalid, 0u, 0u}); // 0 unused
            const uint32_t c_zero_i32 = static_cast<uint32_t>(mod.values.size());
            mod.values.push_back({nm::air::ValueKind::ConstInt, 1u, 0u});
            mod.constants.push_back({nm::air::ValueKind::ConstInt, 1u, 0u});

            nm::air::AirFunction rd_decl;
            rd_decl.name = "air.read_texture_2d.v4f32";
            rd_decl.func_type_id = 9u;
            rd_decl.is_declaration = true;
            rd_decl.value_id = static_cast<uint32_t>(mod.values.size());
            mod.values.push_back({nm::air::ValueKind::Function, 9u, 0u});

            nm::air::AirFunction wr_decl;
            wr_decl.name = "air.write_texture_2d.v4f32";
            wr_decl.func_type_id = 10u;
            wr_decl.is_declaration = true;
            wr_decl.value_id = static_cast<uint32_t>(mod.values.size());
            mod.values.push_back({nm::air::ValueKind::Function, 10u, 1u});

            nm::air::AirFunction fn;
            fn.name = include_write ? "rw_tex_read_and_write" : "rw_tex_read_only";
            fn.func_type_id = 8u;
            fn.is_declaration = false;
            fn.value_id = static_cast<uint32_t>(mod.values.size());
            mod.values.push_back({nm::air::ValueKind::Function, 8u, 2u});
            fn.local_value_base = static_cast<uint32_t>(mod.values.size());

            auto add_arg = [&](uint32_t tid, uint32_t arg_i) -> uint32_t {
                const uint32_t id = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
                fn.local_values.push_back({nm::air::ValueKind::Argument, tid, arg_i});
                fn.arg_value_ids.push_back(id);
                fn.arg_type_ids.push_back(tid);
                return id;
            };
            const uint32_t arg_tex = add_arg(6u, 0u);
            const uint32_t arg_dst = add_arg(7u, 1u);
            const uint32_t arg_gid = add_arg(3u, 2u);

            nm::air::AirBasicBlock bb;
            auto emit_inst = [&](nm::air::AirInst inst, bool has_val) -> uint32_t {
                uint32_t id = 0u;
                const uint32_t ii = static_cast<uint32_t>(bb.insts.size());
                if (has_val) {
                    id = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
                    const uint32_t loc_idx = static_cast<uint32_t>(fn.inst_locs.size());
                    fn.inst_locs.push_back({0u, ii});
                    fn.local_values.push_back({nm::air::ValueKind::Instruction, inst.type_id, loc_idx});
                    inst.value_id = id;
                }
                bb.insts.push_back(std::move(inst));
                return id;
            };

            nm::air::AirInst call_rd;
            call_rd.kind = nm::air::InstKind::Call;
            call_rd.callee_val_id = rd_decl.value_id;
            call_rd.type_id = 4u;
            call_rd.operands = {arg_tex, arg_gid, c_zero_i32};
            const uint32_t call_rd_id = emit_inst(std::move(call_rd), true);

            if (include_write) {
                nm::air::AirInst call_wr;
                call_wr.kind = nm::air::InstKind::Call;
                call_wr.callee_val_id = wr_decl.value_id;
                call_wr.type_id = 0u;
                call_wr.operands = {arg_tex, arg_gid, call_rd_id, c_zero_i32};
                emit_inst(std::move(call_wr), false);
            }

            nm::air::AirInst st;
            st.kind = nm::air::InstKind::Store;
            st.type_id = 0u;
            st.alignment = 16u;
            st.operands = {arg_dst, call_rd_id};
            emit_inst(std::move(st), false);

            nm::air::AirInst ret_i;
            ret_i.kind = nm::air::InstKind::Ret;
            ret_i.type_id = 0u;
            emit_inst(std::move(ret_i), false);

            fn.blocks.push_back(std::move(bb));
            mod.functions.push_back(std::move(rd_decl));
            mod.functions.push_back(std::move(wr_decl));
            mod.functions.push_back(std::move(fn));

            nm::air::AirEntryPointMeta ep;
            ep.stage = nm::air::AirStage::Compute;
            ep.func_val_id = mod.functions[2].value_id;
            ep.func_name = mod.functions[2].name;
            nm::air::AirArgMeta a0; a0.arg_index = 0; a0.kind = nm::air::AirArgKind::Texture; a0.location_index = 0; a0.has_location_index = true; a0.access = 3; // read_write
            nm::air::AirArgMeta a1; a1.arg_index = 1; a1.kind = nm::air::AirArgKind::Buffer; a1.location_index = 0; a1.has_location_index = true; a1.address_space = 1; a1.access = 2;
            nm::air::AirArgMeta a2; a2.arg_index = 2; a2.kind = nm::air::AirArgKind::ThreadPosInGrid;
            ep.inputs = {a0, a1, a2};
            mod.entries.push_back(std::move(ep));
            return mod;
        };

        auto inspect_tex_nir = [&](bool include_write, bool &saw_txf, bool &saw_coh_img_load) -> bool {
            nm::air::AirModule mod = build_rw_tex_mod(include_write);
            nm::air::NmAirCompilerOptions air_copts = gm_mesa_make_amd_air_compiler_options(nullptr);
            air_copts.nir_options = &nir_opts;
            nm::air::NmAirLoweringOptions low_opts;
            low_opts.bindless = true;
            low_opts.local_size_override[0] = 8u;
            low_opts.local_size_override[1] = 8u;
            low_opts.local_size_override[2] = 1u;
            nm::air::NmAirNirOutput nout = nm::air::lower_air_to_nir(air_copts, mod, mod.entries[0], low_opts);
            if (nout.status != nm::air::NM_AIR_OK || !nout.nir) return false;
            saw_txf = false;
            saw_coh_img_load = false;
            nir_foreach_function_impl (impl, nout.nir) {
                nir_foreach_block (block, impl) {
                    nir_foreach_instr (instr, block) {
                        if (instr->type == nir_instr_type_tex &&
                            nir_instr_as_tex(instr)->op == nir_texop_txf) {
                            saw_txf = true;
                        } else if (instr->type == nir_instr_type_intrinsic) {
                            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                            if (intr->intrinsic == nir_intrinsic_bindless_image_load &&
                                (nir_intrinsic_access(intr) & ACCESS_COHERENT) != 0) {
                                saw_coh_img_load = true;
                            }
                        }
                    }
                }
            }
            gm_aco_compute_compile_options copts;
            copts.family = family;
            copts.enable_inline_buffer_sgprs = true;
            gm_aco_compiled_shader compiled = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, copts);
            ralloc_free(nout.nir);
            return compiled.ok;
        };

        bool ro_txf = false, ro_coh = false;
        bool rw_txf = false, rw_coh = false;
        if (!inspect_tex_nir(false, ro_txf, ro_coh) || !ro_txf || ro_coh) {
            std::fprintf(stderr, "FAIL: %s RO read_write texture expected txf=1 coh=0 (got txf=%d coh=%d)\n",
                         family_name, ro_txf, ro_coh);
            return 1;
        }
        if (!inspect_tex_nir(true, rw_txf, rw_coh) || rw_txf || !rw_coh) {
            std::fprintf(stderr, "FAIL: %s RW read_write texture expected txf=0 coh=1 (got txf=%d coh=%d)\n",
                         family_name, rw_txf, rw_coh);
            return 1;
        }
        std::printf("PASS [%s AIR read_write texture opt]: ro_only=txf(L0) rw=coherent_image_load\n",
                    family_name);
    }

    // 5. Per-slot read_write texture L0 caching (read slot 0 -> write slot 1, both access::read_write)
    //    + T# s_load_b256 / S# s_load_b128 + SCOPE_CU vs SCOPE_DEV ISA verification.
    {
        auto build_two_slot_rw_filter_mod = [](bool same_slot_alias) -> nm::air::AirModule {
            nm::air::AirModule mod;
            nm::air::AirType t_void;   t_void.kind = nm::air::TypeKind::Void; // 0
            nm::air::AirType t_i32;    t_i32.kind = nm::air::TypeKind::Integer; t_i32.bit_width = 32; // 1
            nm::air::AirType t_f32;    t_f32.kind = nm::air::TypeKind::Float; // 2
            nm::air::AirType t_v2i32;  t_v2i32.kind = nm::air::TypeKind::Vector; t_v2i32.elem_type = 1; t_v2i32.count = 2; // 3
            nm::air::AirType t_v4f32;  t_v4f32.kind = nm::air::TypeKind::Vector; t_v4f32.elem_type = 2; t_v4f32.count = 4; // 4
            nm::air::AirType t_tex_op; t_tex_op.kind = nm::air::TypeKind::Opaque; t_tex_op.name = "struct._texture_2d_t"; // 5
            nm::air::AirType t_ptex;   t_ptex.kind = nm::air::TypeKind::Pointer; t_ptex.elem_type = 5; t_ptex.addr_space = 1; // 6
            nm::air::AirType t_fn;     t_fn.kind = nm::air::TypeKind::Function; t_fn.elem_type = 0; t_fn.fields = {6, 6, 3}; // 7
            nm::air::AirType t_rd_fn;  t_rd_fn.kind = nm::air::TypeKind::Function; t_rd_fn.elem_type = 4; t_rd_fn.fields = {6, 3, 1}; // 8
            nm::air::AirType t_wr_fn;  t_wr_fn.kind = nm::air::TypeKind::Function; t_wr_fn.elem_type = 0; t_wr_fn.fields = {6, 3, 4, 1}; // 9
            mod.types = {t_void, t_i32, t_f32, t_v2i32, t_v4f32, t_tex_op, t_ptex, t_fn, t_rd_fn, t_wr_fn};

            mod.values.push_back({nm::air::ValueKind::Invalid, 0u, 0u});
            const uint32_t c_zero_i32 = static_cast<uint32_t>(mod.values.size());
            mod.values.push_back({nm::air::ValueKind::ConstInt, 1u, 0u});
            mod.constants.push_back({nm::air::ValueKind::ConstInt, 1u, 0u});

            nm::air::AirFunction rd_decl;
            rd_decl.name = "air.read_texture_2d.v4f32";
            rd_decl.func_type_id = 8u;
            rd_decl.is_declaration = true;
            rd_decl.value_id = static_cast<uint32_t>(mod.values.size());
            mod.values.push_back({nm::air::ValueKind::Function, 8u, 0u});

            nm::air::AirFunction wr_decl;
            wr_decl.name = "air.write_texture_2d.v4f32";
            wr_decl.func_type_id = 9u;
            wr_decl.is_declaration = true;
            wr_decl.value_id = static_cast<uint32_t>(mod.values.size());
            mod.values.push_back({nm::air::ValueKind::Function, 9u, 1u});

            nm::air::AirFunction fn;
            fn.name = same_slot_alias ? "rw_tex_same_slot" : "rw_tex_two_slot_filter";
            fn.func_type_id = 7u;
            fn.is_declaration = false;
            fn.value_id = static_cast<uint32_t>(mod.values.size());
            mod.values.push_back({nm::air::ValueKind::Function, 7u, 2u});
            fn.local_value_base = static_cast<uint32_t>(mod.values.size());

            auto add_arg = [&](uint32_t tid, uint32_t arg_i) -> uint32_t {
                const uint32_t id = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
                fn.local_values.push_back({nm::air::ValueKind::Argument, tid, arg_i});
                fn.arg_value_ids.push_back(id);
                fn.arg_type_ids.push_back(tid);
                return id;
            };
            const uint32_t arg_in  = add_arg(6u, 0u);
            const uint32_t arg_out = add_arg(6u, 1u);
            const uint32_t arg_gid = add_arg(3u, 2u);

            nm::air::AirBasicBlock bb;
            auto emit_inst = [&](nm::air::AirInst inst, bool has_val) -> uint32_t {
                uint32_t id = 0u;
                const uint32_t ii = static_cast<uint32_t>(bb.insts.size());
                if (has_val) {
                    id = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
                    const uint32_t loc_idx = static_cast<uint32_t>(fn.inst_locs.size());
                    fn.inst_locs.push_back({0u, ii});
                    fn.local_values.push_back({nm::air::ValueKind::Instruction, inst.type_id, loc_idx});
                    inst.value_id = id;
                }
                bb.insts.push_back(std::move(inst));
                return id;
            };

            nm::air::AirInst call_rd;
            call_rd.kind = nm::air::InstKind::Call;
            call_rd.callee_val_id = rd_decl.value_id;
            call_rd.type_id = 4u;
            call_rd.operands = {arg_in, arg_gid, c_zero_i32};
            const uint32_t rd_val = emit_inst(std::move(call_rd), true);

            nm::air::AirInst call_wr;
            call_wr.kind = nm::air::InstKind::Call;
            call_wr.callee_val_id = wr_decl.value_id;
            call_wr.type_id = 0u;
            call_wr.operands = {same_slot_alias ? arg_in : arg_out, arg_gid, rd_val, c_zero_i32};
            emit_inst(std::move(call_wr), false);

            nm::air::AirInst ret_i;
            ret_i.kind = nm::air::InstKind::Ret;
            ret_i.type_id = 0u;
            emit_inst(std::move(ret_i), false);

            fn.blocks.push_back(std::move(bb));
            mod.functions.push_back(std::move(rd_decl));
            mod.functions.push_back(std::move(wr_decl));
            mod.functions.push_back(std::move(fn));

            nm::air::AirEntryPointMeta ep;
            ep.stage = nm::air::AirStage::Compute;
            ep.func_val_id = mod.functions[2].value_id;
            ep.func_name = mod.functions[2].name;
            nm::air::AirArgMeta a0; a0.arg_index = 0; a0.kind = nm::air::AirArgKind::Texture; a0.location_index = 0; a0.has_location_index = true; a0.access = 3; // read_write
            nm::air::AirArgMeta a1; a1.arg_index = 1; a1.kind = nm::air::AirArgKind::Texture; a1.location_index = 1; a1.has_location_index = true; a1.access = 3; // read_write
            nm::air::AirArgMeta a2; a2.arg_index = 2; a2.kind = nm::air::AirArgKind::ThreadPosInGrid;
            ep.inputs = {a0, a1, a2};
            mod.entries.push_back(std::move(ep));
            return mod;
        };

        auto run_two_slot = [&](bool same_slot, bool &saw_txf, bool &saw_coh_ld, bool &saw_coh_st,
                                std::string &disasm_out) -> bool {
            nm::air::AirModule mod = build_two_slot_rw_filter_mod(same_slot);
            nm::air::NmAirCompilerOptions air_copts = gm_mesa_make_amd_air_compiler_options(nullptr);
            air_copts.nir_options = &nir_opts;
            nm::air::NmAirLoweringOptions low_opts;
            low_opts.bindless = true;
            low_opts.local_size_override[0] = 8u;
            low_opts.local_size_override[1] = 8u;
            low_opts.local_size_override[2] = 1u;
            nm::air::NmAirNirOutput nout = nm::air::lower_air_to_nir(air_copts, mod, mod.entries[0], low_opts);
            if (nout.status != nm::air::NM_AIR_OK || !nout.nir) return false;
            saw_txf = false;
            saw_coh_ld = false;
            saw_coh_st = false;
            nir_foreach_function_impl (impl, nout.nir) {
                nir_foreach_block (block, impl) {
                    nir_foreach_instr (instr, block) {
                        if (instr->type == nir_instr_type_tex &&
                            nir_instr_as_tex(instr)->op == nir_texop_txf) {
                            saw_txf = true;
                        } else if (instr->type == nir_instr_type_intrinsic) {
                            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                            if (intr->intrinsic == nir_intrinsic_bindless_image_load &&
                                (nir_intrinsic_access(intr) & ACCESS_COHERENT) != 0) saw_coh_ld = true;
                            if (intr->intrinsic == nir_intrinsic_bindless_image_store &&
                                (nir_intrinsic_access(intr) & ACCESS_COHERENT) != 0) saw_coh_st = true;
                        }
                    }
                }
            }
            gm_aco_compute_compile_options copts;
            copts.family = family;
            copts.enable_inline_buffer_sgprs = true;
            copts.record_asm = true;
            gm_aco_compiled_shader compiled = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, copts);
            ralloc_free(nout.nir);
            disasm_out = compiled.disasm;
            return compiled.ok;
        };

        set_env("NM_AIR_NO_TEX_RW_OPT", nullptr);
        bool txf_2s = false, coh_ld_2s = false, coh_st_2s = false;
        std::string disasm_2s;
        const bool ok_2s = run_two_slot(false, txf_2s, coh_ld_2s, coh_st_2s, disasm_2s);
        const bool has_smem_tsharp =
            (disasm_2s.find("s_load_dwordx8") != std::string::npos ||
             disasm_2s.find("s_load_dwordx16") != std::string::npos ||
             disasm_2s.find("s_load_b256") != std::string::npos ||
             disasm_2s.find("s_load_b512") != std::string::npos);
        const bool has_dev_scope_2s =
            (disasm_2s.find("scope:SCOPE_DEV") != std::string::npos ||
             disasm_2s.find(" device ") != std::string::npos ||
             disasm_2s.find("glc") != std::string::npos);
        if (!ok_2s || !txf_2s || coh_ld_2s || coh_st_2s ||
            !has_smem_tsharp || has_dev_scope_2s) {
            std::fprintf(stderr,
                         "FAIL: %s two-slot read_write texture should stay L0-cached (txf=%d coh_ld=%d coh_st=%d):\n%s\n",
                         family_name, txf_2s, coh_ld_2s, coh_st_2s, disasm_2s.c_str());
            return 1;
        }

        // Same-slot in-place read+write MUST keep ACCESS_COHERENT (device scope).
        bool txf_same = false, coh_ld_same = false, coh_st_same = false;
        std::string disasm_same;
        const bool same_ok = run_two_slot(true, txf_same, coh_ld_same, coh_st_same, disasm_same);
        const bool has_dev_scope_same =
            (disasm_same.find("scope:SCOPE_DEV") != std::string::npos ||
             disasm_same.find(" device ") != std::string::npos ||
             disasm_same.find("glc") != std::string::npos);
        if (!same_ok || txf_same || !coh_ld_same || !coh_st_same || !has_dev_scope_same) {
            std::fprintf(stderr,
                         "FAIL: %s same-slot read_write texture must preserve ACCESS_COHERENT (txf=%d coh_ld=%d coh_st=%d):\n%s\n",
                         family_name, txf_same, coh_ld_same, coh_st_same, disasm_same.c_str());
            return 1;
        }

        // Kill-switch NM_AIR_NO_TEX_RW_OPT=1 restores conservative ACCESS_COHERENT on two-slot filter.
        set_env("NM_AIR_NO_TEX_RW_OPT", "1");
        bool txf_ks = false, coh_ld_ks = false, coh_st_ks = false;
        std::string disasm_ks;
        const bool ks_ok = run_two_slot(false, txf_ks, coh_ld_ks, coh_st_ks, disasm_ks);
        set_env("NM_AIR_NO_TEX_RW_OPT", nullptr);
        if (!ks_ok || txf_ks || !coh_ld_ks || !coh_st_ks) {
            std::fprintf(stderr,
                         "FAIL: %s NM_AIR_NO_TEX_RW_OPT=1 kill-switch failed (txf=%d coh_ld=%d coh_st=%d)\n",
                         family_name, txf_ks, coh_ld_ks, coh_st_ks);
            return 1;
        }
        std::printf("PASS [%s per-slot read_write texture opt]: 2-slot=txf+s_load_x8+SCOPE_CU, same-slot=SCOPE_DEV, kill-switch=OK\n",
                    family_name);
    }

    // 7. Pre-descriptor SSBO/UBO b64/b128 vectorization + nuw GFX12 offset:N folding
    //    + wrapping arithmetic soundness + post-NIR live/written buffer masks.
    {
        auto has_load_b128 = [](const std::string &asm_str) {
            return asm_str.find("global_load_b128") != std::string::npos ||
                   asm_str.find("global_load_dwordx4") != std::string::npos;
        };
        auto has_store_b128 = [](const std::string &asm_str) {
            return asm_str.find("global_store_b128") != std::string::npos ||
                   asm_str.find("global_store_dwordx4") != std::string::npos;
        };
        auto has_load_b64 = [](const std::string &asm_str) {
            return asm_str.find("global_load_b64") != std::string::npos ||
                   asm_str.find("global_load_dwordx2") != std::string::npos;
        };
        auto has_store_b64 = [](const std::string &asm_str) {
            return asm_str.find("global_store_b64") != std::string::npos ||
                   asm_str.find("global_store_dwordx2") != std::string::npos;
        };

        // 7a. Adjacent 4x f32 SSBO loads & stores vectorize into global_load_b128 + global_store_b128
        //     and report exact post-NIR live_buffer_mask / written_buffer_mask (slot 0 RO, slot 1 RW).
        {
            nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "ssbo_vec4_copy");
            b.shader->info.internal = false;
            b.shader->info.workgroup_size[0] = 64;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
            nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
            nir_def *base_off = nir_ishl_imm(&b, gid, 4);
            nir_def *src = make_res(b, 0u);
            nir_def *dst = make_res(b, 1u);
            nir_def *v0 = nir_load_ssbo(&b, 1, 32, src, base_off, .align_mul = 4);
            nir_def *v1 = nir_load_ssbo(&b, 1, 32, src, nir_iadd_imm(&b, base_off, 4), .align_mul = 4);
            nir_def *v2 = nir_load_ssbo(&b, 1, 32, src, nir_iadd_imm(&b, base_off, 8), .align_mul = 4);
            nir_def *v3 = nir_load_ssbo(&b, 1, 32, src, nir_iadd_imm(&b, base_off, 12), .align_mul = 4);
            nir_store_ssbo(&b, nir_fadd(&b, v0, v0), dst, base_off, .write_mask = 1, .align_mul = 4);
            nir_store_ssbo(&b, nir_fadd(&b, v1, v1), dst, nir_iadd_imm(&b, base_off, 4), .write_mask = 1, .align_mul = 4);
            nir_store_ssbo(&b, nir_fadd(&b, v2, v2), dst, nir_iadd_imm(&b, base_off, 8), .write_mask = 1, .align_mul = 4);
            nir_store_ssbo(&b, nir_fadd(&b, v3, v3), dst, nir_iadd_imm(&b, base_off, 12), .write_mask = 1, .align_mul = 4);

            gm_aco_compute_compile_options copts;
            copts.family = family;
            copts.enable_inline_buffer_sgprs = true;
            copts.record_asm = true;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
            ralloc_free(b.shader);
            if (!res.ok || !has_load_b128(res.disasm) || !has_store_b128(res.disasm) ||
                res.live_buffer_mask != 0x3u || res.written_buffer_mask != 0x2u) {
                std::fprintf(stderr,
                             "FAIL: %s ssbo vec4 vectorize: ok=%d l128=%d s128=%d live=0x%x wr=0x%x\n%s\n",
                             family_name, res.ok, has_load_b128(res.disasm), has_store_b128(res.disasm),
                             res.live_buffer_mask, res.written_buffer_mask, res.disasm.c_str());
                return 1;
            }
        }

        // 7b. AIR struct GEP (non-const device struct { float a,b,c,d,e,f,g,h; }) lowers through
        //     air_to_nir with nuw struct field offsets -> global_load_b64 + global_store_b64 + offset:16
        //     and proves non-const slot 0 is read-only (live=0x3, written=0x2) while unused slot 2 is 0.
        {
            nm::air::AirModule mod;
            auto add_ty = [&](nm::air::AirType t) -> uint32_t {
                uint32_t id = static_cast<uint32_t>(mod.types.size());
                mod.types.push_back(std::move(t));
                return id;
            };
            nm::air::AirType tv; tv.kind = nm::air::TypeKind::Void; add_ty(tv); // 0
            nm::air::AirType ti32; ti32.kind = nm::air::TypeKind::Integer; ti32.bit_width = 32; add_ty(ti32); // 1
            nm::air::AirType tf32; tf32.kind = nm::air::TypeKind::Float; add_ty(tf32); // 2
            nm::air::AirType tst; tst.kind = nm::air::TypeKind::Struct;
            tst.fields = {2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u}; // 32-byte struct (fields 4,5 at +16,+20)
            add_ty(tst); // 3
            nm::air::AirType tptr_st; tptr_st.kind = nm::air::TypeKind::Pointer;
            tptr_st.elem_type = 3u; tptr_st.addr_space = 1u; add_ty(tptr_st); // 4
            nm::air::AirType tptr_f; tptr_f.kind = nm::air::TypeKind::Pointer;
            tptr_f.elem_type = 2u; tptr_f.addr_space = 1u; add_ty(tptr_f); // 5
            nm::air::AirType tf_sig; tf_sig.kind = nm::air::TypeKind::Function;
            tf_sig.elem_type = 0u; tf_sig.fields = {4u, 4u, 4u, 1u}; add_ty(tf_sig); // 6

            auto add_const_i32 = [&](int64_t v) -> uint32_t {
                uint32_t cid = static_cast<uint32_t>(mod.constants.size());
                nm::air::AirConstant c;
                c.kind = nm::air::ValueKind::ConstInt;
                c.type_id = 1u;
                c.int_val = v;
                mod.constants.push_back(c);
                uint32_t vid = static_cast<uint32_t>(mod.values.size());
                mod.values.push_back({nm::air::ValueKind::ConstInt, 1u, cid});
                return vid;
            };
            mod.values.push_back({nm::air::ValueKind::Invalid, 0u, 0u});
            const uint32_t c0 = add_const_i32(0);
            const uint32_t c1 = add_const_i32(1);
            const uint32_t c4 = add_const_i32(4);
            const uint32_t c5 = add_const_i32(5);

            nm::air::AirFunction fn;
            fn.name = "struct_gep_vec_offset_kernel";
            fn.func_type_id = 6u;
            fn.is_declaration = false;
            fn.value_id = static_cast<uint32_t>(mod.values.size());
            mod.values.push_back({nm::air::ValueKind::Function, 6u, 0u});
            fn.local_value_base = static_cast<uint32_t>(mod.values.size());
            auto add_arg = [&](uint32_t tid) -> uint32_t {
                uint32_t vid = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
                uint32_t aidx = static_cast<uint32_t>(fn.arg_type_ids.size());
                fn.arg_type_ids.push_back(tid);
                fn.arg_value_ids.push_back(vid);
                fn.local_values.push_back({nm::air::ValueKind::Argument, tid, aidx});
                return vid;
            };
            const uint32_t arg_in = add_arg(4u);
            const uint32_t arg_out = add_arg(4u);
            (void)add_arg(4u); // unused slot 2
            const uint32_t arg_gid = add_arg(1u);

            nm::air::AirBasicBlock bb;
            auto emit_inst = [&](nm::air::AirInst inst, bool has_val) -> uint32_t {
                uint32_t id = 0u;
                const uint32_t ii = static_cast<uint32_t>(bb.insts.size());
                if (has_val) {
                    id = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
                    const uint32_t loc_idx = static_cast<uint32_t>(fn.inst_locs.size());
                    fn.inst_locs.push_back({0u, ii});
                    fn.local_values.push_back({nm::air::ValueKind::Instruction, inst.type_id, loc_idx});
                    inst.value_id = id;
                }
                bb.insts.push_back(std::move(inst));
                return id;
            };
            auto emit_gep = [&](uint32_t ptr_v, uint32_t field_c) -> uint32_t {
                nm::air::AirInst g;
                g.kind = nm::air::InstKind::Gep;
                g.type_id = 5u;
                g.aux_type_id = 3u;
                g.operands = {ptr_v, arg_gid, field_c};
                return emit_inst(std::move(g), true);
            };
            auto emit_load = [&](uint32_t ptr_v) -> uint32_t {
                nm::air::AirInst ld;
                ld.kind = nm::air::InstKind::Load;
                ld.type_id = 2u;
                ld.alignment = 4u;
                ld.operands = {ptr_v};
                return emit_inst(std::move(ld), true);
            };
            auto emit_store = [&](uint32_t ptr_v, uint32_t val_v) {
                nm::air::AirInst st;
                st.kind = nm::air::InstKind::Store;
                st.type_id = 0u;
                st.alignment = 4u;
                st.operands = {ptr_v, val_v};
                emit_inst(std::move(st), false);
            };

            const uint32_t p_in0 = emit_gep(arg_in, c0);
            const uint32_t p_in1 = emit_gep(arg_in, c1);
            const uint32_t p_in4 = emit_gep(arg_in, c4);
            const uint32_t p_in5 = emit_gep(arg_in, c5);
            const uint32_t v0 = emit_load(p_in0);
            const uint32_t v1 = emit_load(p_in1);
            const uint32_t v4 = emit_load(p_in4);
            const uint32_t v5 = emit_load(p_in5);
            emit_store(emit_gep(arg_out, c0), v4);
            emit_store(emit_gep(arg_out, c1), v5);
            emit_store(emit_gep(arg_out, c4), v0);
            emit_store(emit_gep(arg_out, c5), v1);

            nm::air::AirInst ret_i;
            ret_i.kind = nm::air::InstKind::Ret;
            ret_i.type_id = 0u;
            emit_inst(std::move(ret_i), false);
            fn.blocks.push_back(std::move(bb));
            mod.functions.push_back(std::move(fn));

            nm::air::AirEntryPointMeta ep;
            ep.stage = nm::air::AirStage::Compute;
            ep.func_val_id = mod.functions[0].value_id;
            ep.func_name = mod.functions[0].name;
            // Deliberately declare all 3 device buffers as read_write (no `const`) in AIR metadata.
            nm::air::AirArgMeta a0; a0.arg_index = 0; a0.kind = nm::air::AirArgKind::Buffer; a0.location_index = 0; a0.has_location_index = true; a0.address_space = 1; a0.access = 3;
            nm::air::AirArgMeta a1; a1.arg_index = 1; a1.kind = nm::air::AirArgKind::Buffer; a1.location_index = 1; a1.has_location_index = true; a1.address_space = 1; a1.access = 3;
            nm::air::AirArgMeta a2; a2.arg_index = 2; a2.kind = nm::air::AirArgKind::Buffer; a2.location_index = 2; a2.has_location_index = true; a2.address_space = 1; a2.access = 3;
            nm::air::AirArgMeta a3; a3.arg_index = 3; a3.kind = nm::air::AirArgKind::ThreadPosInGrid;
            ep.inputs = {a0, a1, a2, a3};
            mod.entries.push_back(std::move(ep));

            nm::air::NmAirCompilerOptions air_copts = gm_mesa_make_amd_air_compiler_options(nullptr);
            air_copts.nir_options = &nir_opts;
            nm::air::NmAirLoweringOptions low_opts;
            low_opts.bindless = true;
            low_opts.local_size_override[0] = 64u;
            low_opts.local_size_override[1] = 1u;
            low_opts.local_size_override[2] = 1u;
            nm::air::NmAirNirOutput nout = nm::air::lower_air_to_nir(air_copts, mod, mod.entries[0], low_opts);
            if (nout.status != nm::air::NM_AIR_OK || !nout.nir) {
                std::fprintf(stderr, "FAIL: %s AIR struct GEP lower failed: status=%d msg=%s\n",
                             family_name, static_cast<int>(nout.status), nout.error_detail.c_str());
                return 1;
            }
            gm_aco_compute_compile_options copts;
            copts.family = family;
            copts.enable_inline_buffer_sgprs = true;
            copts.record_asm = true;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, copts);
            ralloc_free(nout.nir);
            const bool has_off16 = (res.disasm.find("offset:16") != std::string::npos);
            if (!res.ok || !has_load_b64(res.disasm) || !has_store_b64(res.disasm) || !has_off16 ||
                res.live_buffer_mask != 0x3u || res.written_buffer_mask != 0x2u) {
                std::fprintf(stderr,
                             "FAIL: %s AIR struct GEP: ok=%d l64=%d s64=%d off16=%d live=0x%x wr=0x%x\n%s\n",
                             family_name, res.ok, has_load_b64(res.disasm), has_store_b64(res.disasm),
                             has_off16, res.live_buffer_mask, res.written_buffer_mask, res.disasm.c_str());
                return 1;
            }
        }

        // 7c. Soundness: wrapping 32-bit user arithmetic (iadd without nuw) MUST NOT fold into
        //     GFX12 global_load offset:16 (must preserve 32-bit wrap at 0xFFFFFFF0u + 16u == 0u).
        {
            nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "ssbo_wrap_sound");
            b.shader->info.internal = false;
            b.shader->info.workgroup_size[0] = 64;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
            nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
            nir_def *idx_buf = make_res(b, 2u);
            nir_def *src = make_res(b, 0u);
            nir_def *dst = make_res(b, 1u);
            nir_def *raw_off = nir_load_ssbo(&b, 1, 32, idx_buf, nir_ishl_imm(&b, gid, 2), .align_mul = 4);
            // Deliberately non-nuw 32-bit addition: raw_off may be 0xFFFFFFF0u.
            nir_def *wrapped_off = nir_iadd(&b, raw_off, nir_imm_int(&b, 16));
            nir_def *val = nir_load_ssbo(&b, 1, 32, src, wrapped_off, .align_mul = 4);
            nir_store_ssbo(&b, val, dst, nir_ishl_imm(&b, gid, 2), .write_mask = 1, .align_mul = 4);

            gm_aco_compute_compile_options copts;
            copts.family = family;
            copts.enable_inline_buffer_sgprs = true;
            copts.record_asm = true;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
            ralloc_free(b.shader);
            if (!res.ok || res.disasm.find("offset:16") != std::string::npos ||
                res.live_buffer_mask != 0x7u || res.written_buffer_mask != 0x2u) {
                std::fprintf(stderr,
                             "FAIL: %s wrapping 32-bit arithmetic soundness: ok=%d off16=%d live=0x%x wr=0x%x\n%s\n",
                             family_name, res.ok, res.disasm.find("offset:16") != std::string::npos,
                             res.live_buffer_mask, res.written_buffer_mask, res.disasm.c_str());
                return 1;
            }
        }

        // 7d. Post-NIR buffer mask fail-closed contracts: dead-branch store eliminated by DCE,
        //     SSBO atomic sets written bit, pointer/heap/dynamic-slot fail closed to 0x7FFFFFFFu.
        {
            static constexpr uint32_t kAllBufs = 0x7FFFFFFFu;
            gm_aco_compute_compile_options copts;
            copts.family = family;
            copts.enable_inline_buffer_sgprs = true;
            copts.record_asm = false;

            // Dead-branch store to slot 0 + atomic on slot 3 -> live={0,1,3}=0xb, written={1,3}=0xa.
            {
                nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "mask_dce_atomic");
                b.shader->info.workgroup_size[0] = 64;
                nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
                nir_def *off = nir_ishl_imm(&b, gid, 2);
                nir_def *v = nir_load_ssbo(&b, 1, 32, make_res(b, 0u), off, .align_mul = 4);
                nir_if *dead_if = nir_push_if(&b, nir_imm_false(&b));
                nir_store_ssbo(&b, v, make_res(b, 0u), off, .write_mask = 1, .align_mul = 4);
                nir_pop_if(&b, dead_if);
                nir_def *old = nir_ssbo_atomic(&b, 32, make_res(b, 3u), nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                               .atomic_op = nir_atomic_op_iadd);
                nir_store_ssbo(&b, nir_iadd(&b, v, old), make_res(b, 1u), off, .write_mask = 1, .align_mul = 4);
                gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
                ralloc_free(b.shader);
                if (!res.ok || res.live_buffer_mask != 0xBu || res.written_buffer_mask != 0xAu) {
                    std::fprintf(stderr, "FAIL: %s mask DCE+atomic: ok=%d live=0x%x wr=0x%x\n",
                                 family_name, res.ok, res.live_buffer_mask, res.written_buffer_mask);
                    return 1;
                }
            }

            // Global pointer read (no global write) + SSBO write slot 1 -> live=0x7FFFFFFF, written=0x2.
            {
                nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "mask_ptr_read");
                b.shader->info.workgroup_size[0] = 64;
                nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
                nir_def *va = nir_load_ssbo(&b, 1, 64, make_res(b, 0u), nir_imm_int(&b, 0), .align_mul = 8);
                nir_def *val = nir_load_global(&b, 1, 32, va, .align_mul = 4);
                nir_store_ssbo(&b, val, make_res(b, 1u), nir_ishl_imm(&b, gid, 2), .write_mask = 1, .align_mul = 4);
                gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
                ralloc_free(b.shader);
                if (!res.ok || res.live_buffer_mask != kAllBufs || res.written_buffer_mask != 0x2u) {
                    std::fprintf(stderr, "FAIL: %s mask ptr read: ok=%d live=0x%x wr=0x%x\n",
                                 family_name, res.ok, res.live_buffer_mask, res.written_buffer_mask);
                    return 1;
                }
            }

            // Global pointer write -> BOTH live and written fail closed to 0x7FFFFFFF.
            {
                nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "mask_ptr_write");
                b.shader->info.workgroup_size[0] = 64;
                nir_def *va = nir_load_ssbo(&b, 1, 64, make_res(b, 0u), nir_imm_int(&b, 0), .align_mul = 8);
                nir_store_global(&b, nir_imm_int(&b, 42), va, .write_mask = 1, .align_mul = 4);
                gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
                ralloc_free(b.shader);
                if (!res.ok || res.live_buffer_mask != kAllBufs || res.written_buffer_mask != kAllBufs) {
                    std::fprintf(stderr, "FAIL: %s mask ptr write: ok=%d live=0x%x wr=0x%x\n",
                                 family_name, res.ok, res.live_buffer_mask, res.written_buffer_mask);
                    return 1;
                }
            }

            // Tier-2 resource heap image access (desc_set=2) -> BOTH fail closed to 0x7FFFFFFF.
            {
                nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "mask_tier2_heap");
                b.shader->info.workgroup_size[0] = 64;
                nir_def *gid = nir_load_global_invocation_id(&b, 32);
                nir_def *h = nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0), .desc_set = 2, .binding = 0);
                nir_def *px = nir_bindless_image_load(&b, 4, 32, h,
                                                      nir_vec4(&b, nir_channel(&b, gid, 0), nir_channel(&b, gid, 1),
                                                               nir_imm_int(&b, 0), nir_imm_int(&b, 0)),
                                                      nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                                      .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
                nir_store_ssbo(&b, nir_channel(&b, px, 0), make_res(b, 1u),
                               nir_ishl_imm(&b, nir_channel(&b, gid, 0), 2), .write_mask = 1, .align_mul = 4);
                gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
                ralloc_free(b.shader);
                if (!res.ok || res.live_buffer_mask != kAllBufs || res.written_buffer_mask != kAllBufs) {
                    std::fprintf(stderr, "FAIL: %s mask tier2 heap: ok=%d live=0x%x wr=0x%x\n",
                                 family_name, res.ok, res.live_buffer_mask, res.written_buffer_mask);
                    return 1;
                }
            }

            // Dynamic desc_set=0 buffer slot -> BOTH fail closed to 0x7FFFFFFF.
            {
                nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "mask_dyn_slot");
                b.shader->info.workgroup_size[0] = 64;
                nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
                nir_def *dyn_h = nir_vulkan_resource_index(&b, 1, 32, nir_iand_imm(&b, gid, 3), .desc_set = 0, .binding = 0);
                nir_def *v = nir_load_ssbo(&b, 1, 32, dyn_h, nir_imm_int(&b, 0), .align_mul = 4);
                nir_store_ssbo(&b, v, make_res(b, 1u), nir_ishl_imm(&b, gid, 2), .write_mask = 1, .align_mul = 4);
                gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
                ralloc_free(b.shader);
                if (!res.ok || res.live_buffer_mask != kAllBufs || res.written_buffer_mask != kAllBufs) {
                    std::fprintf(stderr, "FAIL: %s mask dyn slot: ok=%d live=0x%x wr=0x%x\n",
                                 family_name, res.ok, res.live_buffer_mask, res.written_buffer_mask);
                    return 1;
                }
            }
        }

        // 7e. Pre-descriptor loop unroll + SSBO vectorize: a bounded 4-iteration loop
        //     reading non-nuw ((gid << 2) + i) * 4 must unroll BEFORE descriptor lowering
        //     and vectorize into a single GFX12 global_load_b128 (without getting trapped
        //     inside u2u64). Also verify GARNET_PRE_DESC_UNROLL=0 kill-switch compiles cleanly.
        {
            auto build_ssbo_loop_shader = [&](const char *name) -> nir_shader * {
                nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "%s", name);
                b.shader->info.internal = false;
                b.shader->info.workgroup_size[0] = 64;
                b.shader->info.workgroup_size[1] = 1;
                b.shader->info.workgroup_size[2] = 1;
                nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
                nir_def *src = make_res(b, 0u);
                nir_def *dst = make_res(b, 1u);
                nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
                nir_variable *acc = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
                nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
                nir_store_var(&b, acc, nir_imm_float(&b, 0.0f), 1);
                nir_loop *loop = nir_push_loop(&b);
                nir_def *i_cur = nir_load_var(&b, iv);
                nir_if *br_if = nir_push_if(&b, nir_uge_imm(&b, i_cur, 4));
                nir_jump(&b, nir_jump_break);
                nir_pop_if(&b, br_if);
                nir_def *elem_idx = nir_iadd(&b, nir_ishl_imm(&b, gid, 2), i_cur);
                nir_def *byte_off = nir_ishl_imm(&b, elem_idx, 2);
                nir_def *v = nir_load_ssbo(&b, 1, 32, src, byte_off, .align_mul = 4);
                nir_store_var(&b, acc, nir_fadd(&b, nir_load_var(&b, acc), v), 1);
                nir_store_var(&b, iv, nir_iadd_imm(&b, i_cur, 1), 1);
                nir_pop_loop(&b, loop);
                nir_store_ssbo(&b, nir_load_var(&b, acc), dst, nir_ishl_imm(&b, gid, 2),
                               .write_mask = 1, .align_mul = 4);
                return b.shader;
            };

            gm_aco_compute_compile_options copts;
            copts.family = family;
            copts.enable_inline_buffer_sgprs = true;
            copts.record_asm = true;

            nir_shader *s_on = build_ssbo_loop_shader("ssbo_pre_desc_unroll_on");
            gm_aco_compiled_shader res_on = gm_mesa_compile_compute_nir_gfx12(s_on, &rad_info, copts);
            ralloc_free(s_on);
            if (!res_on.ok || !has_load_b128(res_on.disasm) ||
                res_on.live_buffer_mask != 0x3u || res_on.written_buffer_mask != 0x2u) {
                std::fprintf(stderr,
                             "FAIL: %s pre-desc loop unroll SSBO b128: ok=%d l128=%d live=0x%x wr=0x%x\n%s\n",
                             family_name, res_on.ok, has_load_b128(res_on.disasm),
                             res_on.live_buffer_mask, res_on.written_buffer_mask, res_on.disasm.c_str());
                return 1;
            }

            setenv("GARNET_PRE_DESC_UNROLL", "0", 1);
            nir_shader *s_off = build_ssbo_loop_shader("ssbo_pre_desc_unroll_off");
            gm_aco_compiled_shader res_off = gm_mesa_compile_compute_nir_gfx12(s_off, &rad_info, copts);
            ralloc_free(s_off);
            unsetenv("GARNET_PRE_DESC_UNROLL");
            if (!res_off.ok) {
                std::fprintf(stderr, "FAIL: %s GARNET_PRE_DESC_UNROLL=0 kill-switch failed: %s\n",
                             family_name, res_off.error.c_str());
                return 1;
            }
        }

        // 7f. ac_nir_opt_flip_if_for_mem_loads must survive GARNET_LATE_SMEM_FLAG to ACO:
        //     for `if (gid < bound) { v = global_load(buf0[gid]); } else { v = 0.0f; }`,
        //     the flipped branch must emit `v_mov_b32 ... 0` BEFORE the exec swap (`s_xor_b64`)
        //     and `global_load_b32` AFTER the exec swap (avoiding GFX12 VMEM->VALU WaW).
        {
            auto build_flip_if_shader = [&](const char *name) -> nir_shader * {
                nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "%s", name);
                b.shader->info.internal = false;
                b.shader->info.workgroup_size[0] = 64;
                b.shader->info.workgroup_size[1] = 1;
                b.shader->info.workgroup_size[2] = 1;
                nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
                nir_def *src = make_res(b, 0u);
                nir_def *dst = make_res(b, 1u);
                nir_def *ubo = make_res(b, 2u);
                nir_def *bound = nir_load_ubo(&b, 1, 32, ubo, nir_imm_int(&b, 0),
                                              .align_mul = 4, .range_base = 0, .range = 16);
                nir_if *nif = nir_push_if(&b, nir_ult(&b, gid, bound));
                nir_def *v_then = nir_load_ssbo(&b, 1, 32, src, nir_ishl_imm(&b, gid, 2), .align_mul = 4);
                nir_push_else(&b, nif);
                nir_def *v_else = nir_imm_float(&b, 0.0f);
                nir_pop_if(&b, nif);
                nir_def *v = nir_if_phi(&b, v_then, v_else);
                nir_store_ssbo(&b, v, dst, nir_ishl_imm(&b, gid, 2), .write_mask = 1, .align_mul = 4);
                return b.shader;
            };

            gm_aco_compute_compile_options copts;
            copts.family = family;
            copts.enable_inline_buffer_sgprs = true;
            copts.record_asm = true;

            nir_shader *s_flip = build_flip_if_shader("flip_if_mem_on");
            gm_aco_compiled_shader res_flip = gm_mesa_compile_compute_nir_gfx12(s_flip, &rad_info, copts);
            ralloc_free(s_flip);

            setenv("GARNET_NO_OPT_FLIP_IF_MEM", "1", 1);
            nir_shader *s_noflip = build_flip_if_shader("flip_if_mem_off");
            gm_aco_compiled_shader res_noflip = gm_mesa_compile_compute_nir_gfx12(s_noflip, &rad_info, copts);
            ralloc_free(s_noflip);
            unsetenv("GARNET_NO_OPT_FLIP_IF_MEM");

            auto find_any = [](const std::string &s, const char *a, const char *b) -> size_t {
                size_t p = s.find(a);
                if (p == std::string::npos) p = s.find(b);
                return p;
            };
            const size_t flip_swap = find_any(res_flip.disasm, "s_andn2_b64", "s_xor_b64");
            const size_t flip_ld = find_any(res_flip.disasm, "global_load_dword", "global_load_b32");
            const size_t noflip_swap = find_any(res_noflip.disasm, "s_andn2_b64", "s_xor_b64");
            const size_t noflip_ld = find_any(res_noflip.disasm, "global_load_dword", "global_load_b32");
            if (!res_flip.ok || !res_noflip.ok ||
                flip_swap == std::string::npos || flip_ld == std::string::npos || flip_ld < flip_swap ||
                noflip_swap == std::string::npos || noflip_ld == std::string::npos || noflip_ld > noflip_swap) {
                std::fprintf(stderr,
                             "FAIL: %s flip_if_for_mem_loads ordering: ok=(%d,%d) flip(swap=%zu ld=%zu) noflip(swap=%zu ld=%zu)\n"
                             "--- FLIP ON ---\n%s\n--- FLIP OFF ---\n%s\n",
                             family_name, res_flip.ok, res_noflip.ok,
                             flip_swap, flip_ld, noflip_swap, noflip_ld,
                             res_flip.disasm.c_str(), res_noflip.disasm.c_str());
                return 1;
            }
        }

        // 7g. Post-unroll uniform global atomic subgroup coalescing: an atomic whose offset
        //     only simplifies to a uniform value AFTER loop unroll + algebraic folding must
        //     still be coalesced via subgroup reduction (single-lane global_atomic_add).
        {
            nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "post_unroll_uniform_atomic");
            b.shader->info.internal = false;
            b.shader->info.workgroup_size[0] = 64;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
            nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
            nir_def *wg = nir_channel(&b, nir_load_workgroup_id(&b), 0);
            nir_def *cnt = make_res(b, 0u);
            nir_def *dst = make_res(b, 1u);
            nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
            nir_variable *sum = nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
            nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
            nir_store_var(&b, sum, nir_imm_int(&b, 0), 1);
            nir_loop *loop = nir_push_loop(&b);
            nir_def *i_cur = nir_load_var(&b, iv);
            nir_if *br_if = nir_push_if(&b, nir_uge_imm(&b, i_cur, 2));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, br_if);
            // Offset looks divergent before nir_opt_algebraic simplifies (gid ^ gid) -> 0
            // and loop unroll exposes constant i_cur; post-unroll uniform atomics must fold it.
            nir_def *fake_div = nir_ixor(&b, gid, gid);
            nir_def *off = nir_ishl_imm(&b, nir_iadd(&b, nir_iadd(&b, wg, i_cur), fake_div), 2);
            nir_def *old = nir_ssbo_atomic(&b, 32, cnt, off, nir_imm_int(&b, 1),
                                           .atomic_op = nir_atomic_op_iadd);
            nir_store_var(&b, sum, nir_iadd(&b, nir_load_var(&b, sum), old), 1);
            nir_store_var(&b, iv, nir_iadd_imm(&b, i_cur, 1), 1);
            nir_pop_loop(&b, loop);
            nir_store_ssbo(&b, nir_load_var(&b, sum), dst, nir_ishl_imm(&b, gid, 2),
                           .write_mask = 1, .align_mul = 4);

            gm_aco_compute_compile_options copts;
            copts.family = family;
            copts.enable_inline_buffer_sgprs = true;
            copts.record_asm = true;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
            ralloc_free(b.shader);
            const bool has_wave_reduce =
                (res.disasm.find("s_bcnt1_i32_b64") != std::string::npos ||
                 res.disasm.find("v_mbcnt_lo_u32_b32") != std::string::npos);
            const bool has_atomic = (res.disasm.find("global_atomic_add") != std::string::npos);
            if (!res.ok || !has_wave_reduce || !has_atomic) {
                std::fprintf(stderr,
                             "FAIL: %s post-unroll uniform atomic: ok=%d wave_reduce=%d atomic=%d\n%s\n",
                             family_name, res.ok, has_wave_reduce, has_atomic, res.disasm.c_str());
                return 1;
            }
        }

        // 7h. Post-unroll nir_opt_idiv_const: an integer division whose divisor only
        //     becomes constant AFTER bounded loop unrolling must strength-reduce to
        //     shift / magic-mul rather than prematurely expanding via nir_lower_idiv.
        {
            nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "post_unroll_idiv_const");
            b.shader->info.internal = false;
            b.shader->info.workgroup_size[0] = 64;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
            nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
            nir_def *src = make_res(b, 0u);
            nir_def *dst = make_res(b, 1u);
            nir_def *x = nir_load_ssbo(&b, 1, 32, src, nir_ishl_imm(&b, gid, 2), .align_mul = 4);
            nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
            nir_variable *sum = nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
            nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
            nir_store_var(&b, sum, nir_imm_int(&b, 0), 1);
            nir_loop *loop = nir_push_loop(&b);
            nir_def *i_cur = nir_load_var(&b, iv);
            nir_if *br_if = nir_push_if(&b, nir_uge_imm(&b, i_cur, 2));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, br_if);
            nir_def *divisor = nir_iadd_imm(&b, i_cur, 3);
            nir_def *q = nir_udiv(&b, x, divisor);
            nir_store_var(&b, sum, nir_iadd(&b, nir_load_var(&b, sum), q), 1);
            nir_store_var(&b, iv, nir_iadd_imm(&b, i_cur, 1), 1);
            nir_pop_loop(&b, loop);
            nir_store_ssbo(&b, nir_load_var(&b, sum), dst, nir_ishl_imm(&b, gid, 2),
                           .write_mask = 1, .align_mul = 4);

            gm_aco_compute_compile_options copts;
            copts.family = family;
            copts.enable_inline_buffer_sgprs = true;
            copts.record_asm = true;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
            ralloc_free(b.shader);
            const bool has_soft_idiv =
                res.disasm.find("v_rcp_f32") != std::string::npos ||
                res.disasm.find("v_cvt_f32_u32") != std::string::npos;
            if (!res.ok || has_soft_idiv) {
                std::fprintf(stderr,
                             "FAIL: %s post-unroll idiv_const fell back to software idiv (ok=%d):\n%s\n",
                             family_name, res.ok, res.disasm.c_str());
                return 1;
            }
        }

        std::printf("PASS [%s SSBO vec/offset + post-NIR buffer masks + pre-desc unroll + flip-if + uniform-atomic + post-unroll idiv]: ALL OK\n",
                    family_name);
    }

    return 0;
}

} // namespace

int main(int argc, char **argv) {
    if (test_air_constant_contracts() != 0) return 1;
    if (test_bfloat_rte_conversion() != 0) return 1;
    std::string bc_path = "fixtures/air_e2e_kernels.bc";
    std::string core_intrinsics_bc_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bc") == 0 && i + 1 < argc) {
            bc_path = argv[++i];
        } else if (std::strcmp(argv[i], "--core-intrinsics-bc") == 0 && i + 1 < argc) {
            core_intrinsics_bc_path = argv[++i];
        }
    }

    if (!core_intrinsics_bc_path.empty()) {
        std::vector<uint8_t> raw_core_intrinsics_bc;
        if (!read_file_bytes(core_intrinsics_bc_path, raw_core_intrinsics_bc)) {
            std::fprintf(stderr, "FAIL: unable to read AIR core intrinsics bitcode fixture: %s\n",
                         core_intrinsics_bc_path.c_str());
            return 1;
        }

        const std::vector<uint8_t> core_intrinsics_mtlb_bytes = build_mtlb_archive(
            {"core_intrinsics_kernel"}, raw_core_intrinsics_bc);

        glsl_type_singleton_init_or_ref();
        int rc = 0;
        if (run_core_intrinsics_for_family(core_intrinsics_mtlb_bytes, CHIP_GFX1200, "gfx1200") != 0)
            rc = 1;
        if (run_core_intrinsics_for_family(core_intrinsics_mtlb_bytes, CHIP_GFX1201, "gfx1201") != 0)
            rc = 1;
        glsl_type_singleton_decref();

        if (rc == 0)
            std::printf("ALL CORE INTRINSICS AIR->NIR->ACO GFX1200/GFX1201 TESTS PASSED!\n");
        return rc;
    }

    std::vector<uint8_t> raw_bc;
    if (!read_file_bytes(bc_path, raw_bc)) {
        std::fprintf(stderr, "FAIL: unable to read AIR bitcode fixture: %s\n", bc_path.c_str());
        return 1;
    }

    const std::vector<uint8_t> mtlb_bytes = build_mtlb_archive(
        {"vec_add_kernel", "loop_accum_kernel", "simd_ballot_kernel", "texture_feedback",
         "simd_fill_default_width_kernel", "simd_fill_u32_kernel", "simd_fill_v4f16_kernel",
         "bf16_convert_kernel", "wide_vec64_phi_spill_kernel", "agx3_yield_kernel",
         "struct_align_copy_kernel", "packed_struct_align1_kernel", "memset_word_kernel",
         "atan2_fast_pow_kernel"}, raw_bc);

    glsl_type_singleton_init_or_ref();

    const gm_mesa_abi_snapshot abi = gm_mesa_get_abi_snapshot();
    std::printf("E2E ABI: build=%s commit=%s hash=0x%016llx debug_val=%d\n",
                GARNET_MESA_BUILD_TYPE, GARNET_MESA_COMMIT,
                static_cast<unsigned long long>(abi.abi_hash),
                abi.debug_validation_enabled ? 1 : 0);

    if (run_air_e2e_for_family(mtlb_bytes, CHIP_GFX1200, "gfx1200") != 0)
        return 1;
    if (run_air_e2e_for_family(mtlb_bytes, CHIP_GFX1201, "gfx1201") != 0)
        return 1;
    if (run_wmma_proof_for_family(CHIP_GFX1200, "gfx1200") != 0)
        return 1;
    if (run_wmma_proof_for_family(CHIP_GFX1201, "gfx1201") != 0)
        return 1;
    if (run_gfx12_compute_opt_checks_for_family(CHIP_GFX1200, "gfx1200") != 0)
        return 1;
    if (run_gfx12_compute_opt_checks_for_family(CHIP_GFX1201, "gfx1201") != 0)
        return 1;

    glsl_type_singleton_decref();
    std::printf("ALL END-TO-END AIR->NIR->ACO GFX1200/GFX1201 & WMMA TESTS PASSED!\n");
    return 0;
}
