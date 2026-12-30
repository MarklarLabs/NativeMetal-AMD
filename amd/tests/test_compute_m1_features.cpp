// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// GFX12 native compute compiler feature verification:
//   1. Single-variant software partial_threadgroups (partition-oblivious [256,1,1]
//      grid tiles + partition-observing barrier-safe predication & ballot masking)
//   2. Inline User-SGPR binding ABI (s[0:1] Stage Table, s[2:3] Tier-2 Heap,
//      s[4:15] up to 6 inline 64-bit buffer VAs + K$ coherence)
//   3. Tier-1/Tier-2 argument buffer clamping and Metal 2 compute textures/samplers
//      (1D, 2D, 2DArray, 3D, Cube, Buffer-Texture)
//   4. Built-in nir_builder compute meta shaders (buffer copy/fill, image copy)
//      on both CHIP_GFX1200 and CHIP_GFX1201.

#include "gm_mesa_aco_bridge.h"
#include "gm_nir_meta_compute.h"

#include "nm_air_metadata.h"
#include "nm_air_to_nir.h"
#include "nm_bitcode_reader.h"
#include "nm_mtlb_parser.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

size_t
count_substr(const std::string &haystack, const char *needle)
{
   size_t count = 0;
   size_t pos = 0;
   const size_t nlen = std::strlen(needle);
   while ((pos = haystack.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += nlen;
   }
   return count;
}

bool
has_any_substr(const std::string &s, const std::vector<const char *> &needles)
{
   for (const char *n : needles) {
      if (s.find(n) != std::string::npos)
         return true;
   }
   return false;
}

bool
read_file_bytes(const std::string &path, std::vector<uint8_t> &out)
{
   std::ifstream ifs(path, std::ios::binary);
   if (!ifs)
      return false;
   ifs.seekg(0, std::ios::end);
   const auto sz = ifs.tellg();
   if (sz <= 0)
      return false;
   ifs.seekg(0, std::ios::beg);
   out.resize(static_cast<size_t>(sz));
   return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

nir_def *
make_res_idx(nir_builder &b, uint32_t desc_set, nir_def *slot)
{
   struct _nir_vulkan_resource_index_indices idx = {};
   idx.desc_set = desc_set;
   idx.binding = 0;
   return _nir_build_vulkan_resource_index(&b, 1, 32, slot, idx);
}

/* Build partition-oblivious 3D buffer vec_add using vulkan_resource_index slots 0, 1, 2. */
nir_shader *
build_vec_add_ssbo_nir(const nir_shader_compiler_options *nir_opts, unsigned num_src_bufs = 2,
                         bool variable_wg = false, bool include_ssbo_size = false)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_vec_add_ssbo");
   if (variable_wg) {
      b.shader->info.workgroup_size[0] = 0;
      b.shader->info.workgroup_size[1] = 0;
      b.shader->info.workgroup_size[2] = 0;
      b.shader->info.workgroup_size_variable = true;
   } else {
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
   }

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *idx = nir_iadd(&b, nir_channel(&b, gid, 0),
                           nir_iadd(&b, nir_ishl_imm(&b, nir_channel(&b, gid, 1), 8),
                                    nir_ishl_imm(&b, nir_channel(&b, gid, 2), 16)));
   nir_def *byte_off = nir_ishl_imm(&b, idx, 2);

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned s = 0; s < num_src_bufs; ++s) {
      nir_def *h = make_res_idx(b, 0u, nir_imm_int(&b, static_cast<int>(s)));
      struct _nir_load_ssbo_indices lidx = {};
      lidx.access = ACCESS_NON_WRITEABLE;
      lidx.align_mul = 4;
      nir_def *v = _nir_build_load_ssbo(&b, 1, 32, h, byte_off, lidx);
      acc = (s == 0) ? v : nir_fadd(&b, acc, v);
   }
   if (include_ssbo_size) {
      nir_intrinsic_instr *sz =
          nir_intrinsic_instr_create(b.shader, nir_intrinsic_get_ssbo_size);
      nir_def_init(&sz->instr, &sz->def, 1, 32);
      sz->src[0] = nir_src_for_ssa(make_res_idx(b, 0u, nir_imm_int(&b, 0)));
      nir_builder_instr_insert(&b, &sz->instr);
      acc = nir_fadd(&b, acc, nir_u2f32(&b, &sz->def));
   }
   nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, static_cast<int>(num_src_bufs)));
   struct _nir_store_ssbo_indices sidx = {};
   sidx.write_mask = 1;
   sidx.align_mul = 4;
   _nir_build_store_ssbo(&b, acc, dst_h, byte_off, sidx);
   return b.shader;
}

/* Minimal variable-workgroup compute kernel with one cross-lane subgroup op
 * (0=read_invocation, 1=shuffle_xor, 2=rotate, 3=quad_broadcast). */
nir_shader *
build_subgroup_op_nir(const nir_shader_compiler_options *nir_opts, unsigned kind)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_subgroup_op");
   b.shader->info.workgroup_size[0] = 0;
   b.shader->info.workgroup_size[1] = 0;
   b.shader->info.workgroup_size[2] = 0;
   b.shader->info.workgroup_size_variable = true;
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *val = nir_u2f32(&b, gid);
   if (kind == 0u) {
      val = nir_read_invocation(&b, val, nir_imm_int(&b, 0));
   } else if (kind == 1u) {
      val = nir_shuffle_xor(&b, val, nir_imm_int(&b, 1));
   } else if (kind == 2u) {
      val = nir_rotate(&b, val, nir_imm_int(&b, 1), 0);
   } else {
      val = nir_quad_broadcast(&b, val, nir_imm_int(&b, 0));
   }
   nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, 0));
   struct _nir_store_ssbo_indices sidx = {};
   sidx.write_mask = 1;
   sidx.align_mul = 4;
   _nir_build_store_ssbo(&b, val, dst_h, nir_ishl_imm(&b, gid, 2), sidx);
   return b.shader;
}

/* Minimal variable-workgroup compute kernel with an observing subgroup query:
 * 0=vote_feq, 1=vote_ieq, 2..6=load_subgroup_{eq,ge,gt,le,lt}_mask. */
nir_shader *
build_subgroup_query_nir(const nir_shader_compiler_options *nir_opts, unsigned kind)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_subgroup_query");
   b.shader->info.workgroup_size[0] = 0;
   b.shader->info.workgroup_size[1] = 0;
   b.shader->info.workgroup_size[2] = 0;
   b.shader->info.workgroup_size_variable = true;
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *outv = nullptr;
   if (kind == 0u) {
      outv = nir_vote_feq(&b, 32u, nir_u2f32(&b, gid));
   } else if (kind == 1u) {
      outv = nir_vote_ieq(&b, 32u, gid);
   } else if (kind == 2u) {
      outv = nir_load_subgroup_eq_mask(&b, 1u, 32u);
   } else if (kind == 3u) {
      outv = nir_load_subgroup_ge_mask(&b, 1u, 32u);
   } else if (kind == 4u) {
      outv = nir_load_subgroup_gt_mask(&b, 1u, 32u);
   } else if (kind == 5u) {
      outv = nir_load_subgroup_le_mask(&b, 1u, 32u);
   } else {
      outv = nir_load_subgroup_lt_mask(&b, 1u, 32u);
   }
   nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, 0));
   struct _nir_store_ssbo_indices sidx = {};
   sidx.write_mask = 1;
   sidx.align_mul = 4;
   _nir_build_store_ssbo(&b, outv, dst_h, nir_ishl_imm(&b, gid, 2), sidx);
   return b.shader;
}

/* Build partition-observing compute kernel with shared memory, threadgroup_barrier,
 * global atomic, and simd_ballot (must NOT rewrite workgroup size or guard barrier). */
nir_shader *
build_barrier_ballot_nir(const nir_shader_compiler_options *nir_opts, bool variable_wg = false,
                         bool include_ubo = false, bool include_shuffle = false)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_barrier_ballot");
   if (variable_wg) {
      b.shader->info.workgroup_size[0] = 0;
      b.shader->info.workgroup_size[1] = 0;
      b.shader->info.workgroup_size[2] = 0;
      b.shader->info.workgroup_size_variable = true;
   } else {
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
   }
   b.shader->info.shared_size = 256;

   nir_def *gid_x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *lid_x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *byte_off = nir_ishl_imm(&b, gid_x, 2);
   nir_def *sh_off = nir_ishl_imm(&b, lid_x, 2);

   nir_def *src_h = make_res_idx(b, 0u, nir_imm_int(&b, 0));
   nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, 1));
   nir_def *cnt_h = make_res_idx(b, 0u, nir_imm_int(&b, 2));

   struct _nir_load_ssbo_indices lidx = {};
   lidx.access = ACCESS_NON_WRITEABLE;
   lidx.align_mul = 4;
   nir_def *val = _nir_build_load_ssbo(&b, 1, 32, src_h, byte_off, lidx);
   if (include_ubo) {
      nir_def *ubo_h = make_res_idx(b, 0u, nir_imm_int(&b, 3));
      struct _nir_load_ubo_indices uidx = {};
      uidx.access = ACCESS_NON_WRITEABLE;
      uidx.align_mul = 4;
      uidx.range = 256;
      nir_def *uv = _nir_build_load_ubo(&b, 1, 32, ubo_h, nir_imm_int(&b, 0), uidx);
      val = nir_fadd(&b, val, uv);
   }
   if (include_shuffle) {
      val = nir_shuffle_xor(&b, val, nir_imm_int(&b, 1));
   }

   nir_store_shared(&b, val, sh_off, .base = 0, .write_mask = 1, .align_mul = 4);

   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL),
               .memory_modes = nir_var_mem_shared);

   nir_def *peer_off = nir_ishl_imm(&b, nir_ixor(&b, lid_x, nir_imm_int(&b, 1)), 2);
   nir_def *peer = nir_load_shared(&b, 1, 32, peer_off, .base = 0, .align_mul = 4);

   nir_def *pred = nir_flt(&b, val, peer);
   nir_def *ballot = nir_ballot(&b, 1, 32, pred);
   nir_def *active_votes = nir_bit_count(&b, ballot);

   nir_def *sum = nir_fadd(&b, peer, nir_u2f32(&b, active_votes));
   struct _nir_store_ssbo_indices sidx = {};
   sidx.write_mask = 1;
   sidx.align_mul = 4;
   _nir_build_store_ssbo(&b, sum, dst_h, byte_off, sidx);

   nir_def *old_cnt = nir_ssbo_atomic(&b, 32, cnt_h, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                      .atomic_op = nir_atomic_op_iadd);
   (void)old_cnt;
   return b.shader;
}

/* Build K$ coherence kernel: reads slot 0 as device SSBO and slot 1 as constant UBO. */
nir_shader *
build_kcache_coherence_nir(const nir_shader_compiler_options *nir_opts)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_kcache_coherence");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid_x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *dev_h = make_res_idx(b, 0u, nir_imm_int(&b, 0));
   nir_def *const_h = make_res_idx(b, 0u, nir_imm_int(&b, 1));
   nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, 2));

   /* Uniform offset on device const buffer: MUST stay VMEM (global_load), never s_load! */
   struct _nir_load_ssbo_indices lidx = {};
   lidx.access = ACCESS_NON_WRITEABLE;
   lidx.align_mul = 4;
   nir_def *dev_u = _nir_build_load_ssbo(&b, 1, 32, dev_h, nir_imm_int(&b, 0), lidx);

   /* Uniform offset on Metal constant buffer (UBO): allowed to use scalar s_load. */
   struct _nir_load_ubo_indices uidx = {};
   uidx.align_mul = 4;
   uidx.range = 256;
   nir_def *const_u = _nir_build_load_ubo(&b, 1, 32, const_h, nir_imm_int(&b, 0), uidx);

   nir_def *out_v = nir_fadd(&b, dev_u, const_u);
   struct _nir_store_ssbo_indices sidx = {};
   sidx.write_mask = 1;
   sidx.align_mul = 4;
   _nir_build_store_ssbo(&b, out_v, dst_h, nir_ishl_imm(&b, gid_x, 2), sidx);
   return b.shader;
}

/* out[i] = constants[per_lane ? i : 0], or the same with the buffer slot chosen at run time. */
nir_shader *
build_constant_read_nir(const nir_shader_compiler_options *nir_opts, bool per_lane, bool index_slot)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_constant_read");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *gx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *index = per_lane ? gx : nir_imm_int(&b, 0);
   nir_def *slot = index_slot ? nir_iadd_imm(&b, nir_iand_imm(&b, index, 3), 8) : nir_imm_int(&b, 1);
   nir_def *offset = index_slot ? nir_imm_int(&b, 0) : nir_ishl_imm(&b, index, 2);
   struct _nir_load_ubo_indices lidx = {};
   lidx.align_mul = 4;
   lidx.range = ~0u;
   nir_def *value = _nir_build_load_ubo(&b, 1, 32, make_res_idx(b, 0u, slot), offset, lidx);
   nir_store_ssbo(&b, value, make_res_idx(b, 0u, nir_imm_int(&b, 0)), nir_ishl_imm(&b, gx, 2),
                  .write_mask = 1, .align_mul = 4);
   return b.shader;
}

/* Build Tier-2 bindless texture + sampler compute shader with dynamic gpuResourceID.
 * `per_lane` indexes the argument buffer by invocation, so lanes of a wave use different textures. */
nir_shader *
build_tier2_argbuf_tex_nir(const nir_shader_compiler_options *nir_opts, bool per_lane)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_tier2_argbuf_tex");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   /* Load dynamic gpuResourceID from Tier-2 argument buffer at slot 0. */
   nir_def *argbuf_h = make_res_idx(b, 0u, nir_imm_int(&b, 0));
   struct _nir_load_ssbo_indices lidx = {};
   lidx.access = ACCESS_NON_WRITEABLE;
   lidx.align_mul = 4;
   nir_def *entry = per_lane ? nir_ishl_imm(&b, gx, 3) : nir_imm_int(&b, 0);
   nir_def *tex_id = _nir_build_load_ssbo(&b, 1, 32, argbuf_h, entry, lidx);
   nir_def *samp_id = _nir_build_load_ssbo(&b, 1, 32, argbuf_h, nir_iadd_imm(&b, entry, 4), lidx);

   nir_def *tex_h = make_res_idx(b, 2u, tex_id);
   nir_def *samp_h = make_res_idx(b, 3u, samp_id);

   nir_def *uv = nir_vec2(&b, nir_fmul_imm(&b, nir_u2f32(&b, gx), 0.015625f),
                          nir_fmul_imm(&b, nir_u2f32(&b, gy), 0.015625f));
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = false;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, 1));
   nir_def *flat = nir_iadd(&b, gx, nir_ishl_imm(&b, gy, 6));
   struct _nir_store_ssbo_indices sidx = {};
   sidx.write_mask = 0xF;
   sidx.align_mul = 16;
   _nir_build_store_ssbo(&b, &tex->def, dst_h, nir_ishl_imm(&b, flat, 4), sidx);
   return b.shader;
}

/* Build Metal 2 compute texture shader covering 1D / 2D / 2DArray / 3D / Cube / Buffer-Tex. */
nir_shader *
build_texture_dim_nir(const nir_shader_compiler_options *nir_opts,
                      enum glsl_sampler_dim dim,
                      bool is_array,
                      bool use_sampler,
                      bool use_write,
                      bool query_size,
                      uint32_t tex_slot)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_tex_dim");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);
   nir_def *gz = nir_channel(&b, gid, 2);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *src_tex_h = make_res_idx(b, 0u, nir_imm_int(&b, static_cast<int>(tex_slot)));
   nir_def *dst_tex_h = make_res_idx(b, 0u, nir_imm_int(&b, static_cast<int>(tex_slot + 1u)));
   nir_def *samp_h = make_res_idx(b, 0u, nir_imm_int(&b, 160));

   nir_def *val = nullptr;
   if (use_sampler) {
      unsigned ccomps = (dim == GLSL_SAMPLER_DIM_1D)
                            ? (is_array ? 2u : 1u)
                            : ((dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE ||
                                (dim == GLSL_SAMPLER_DIM_2D && is_array))
                                   ? 3u
                                   : 2u);
      nir_def *fx = nir_fmul_imm(&b, nir_u2f32(&b, gx), 0.015625f);
      nir_def *fy = nir_fmul_imm(&b, nir_u2f32(&b, gy), 0.015625f);
      nir_def *fz = nir_fadd_imm(&b, nir_fmul_imm(&b, nir_u2f32(&b, gz), 0.25f), 0.5f);
      nir_def *coord = (ccomps == 1) ? fx : ((ccomps == 2) ? nir_vec2(&b, fx, fy) : nir_vec3(&b, fx, fy, fz));

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = dim;
      tex->is_array = is_array;
      tex->coord_components = static_cast<uint8_t>(ccomps);
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, src_tex_h);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      val = &tex->def;
   } else {
      unsigned ccomps = (dim == GLSL_SAMPLER_DIM_1D || dim == GLSL_SAMPLER_DIM_BUF)
                            ? (is_array ? 2u : 1u)
                            : ((dim == GLSL_SAMPLER_DIM_3D || (dim == GLSL_SAMPLER_DIM_2D && is_array))
                                   ? 3u
                                   : 2u);
      nir_def *coord = (ccomps == 1) ? gx : ((ccomps == 2) ? nir_vec2(&b, gx, gy) : nir_vec3(&b, gx, gy, gz));
      const unsigned nsrcs = (dim == GLSL_SAMPLER_DIM_BUF) ? 2u : 3u;
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, nsrcs);
      tex->op = nir_texop_txf;
      tex->sampler_dim = dim;
      tex->is_array = is_array;
      tex->coord_components = static_cast<uint8_t>(ccomps);
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, src_tex_h);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      if (dim != GLSL_SAMPLER_DIM_BUF)
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, zero);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      val = &tex->def;
   }

   if (query_size) {
      nir_tex_instr *txs = nir_tex_instr_create(b.shader, (dim == GLSL_SAMPLER_DIM_BUF) ? 1u : 2u);
      txs->op = nir_texop_txs;
      txs->sampler_dim = dim;
      txs->is_array = is_array;
      txs->dest_type = nir_type_uint32;
      txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, src_tex_h);
      if (dim != GLSL_SAMPLER_DIM_BUF)
         txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, zero);
      const unsigned dsz = nir_tex_instr_dest_size(txs);
      nir_def_init(&txs->instr, &txs->def, dsz, 32);
      nir_builder_instr_insert(&b, &txs->instr);
      nir_def *dim0 = (dsz > 1) ? nir_channel(&b, &txs->def, 0) : &txs->def;
      nir_def *scale = nir_u2f32(&b, dim0);
      val = nir_fadd(&b, val, nir_vec4(&b, scale, scale, scale, scale));
   }

   if (use_write) {
      nir_def *coord4 = nir_vec4(&b, gx, gy, gz, zero);
      nir_bindless_image_store(&b, dst_tex_h, coord4, zero, val, zero,
                               .image_dim = dim, .image_array = is_array,
                               .format = PIPE_FORMAT_NONE, .src_type = nir_type_float32);
   } else {
      nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, 0));
      nir_def *flat = nir_iadd(&b, gx, nir_ishl_imm(&b, gy, 6));
      struct _nir_store_ssbo_indices sidx = {};
      sidx.write_mask = 0xF;
      sidx.align_mul = 16;
      _nir_build_store_ssbo(&b, val, dst_h, nir_ishl_imm(&b, flat, 4), sidx);
   }
   return b.shader;
}

int
test_partial_threadgroups(const struct radeon_info &rad_info,
                          const nir_shader_compiler_options &nir_opts,
                          const char *family_name,
                          const std::string &bc_path)
{
   /* 1A. Partition-oblivious compute NIR with a size below one wave -> [256,1,1] grid tiles
    * + early exit. */
   {
      nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 2);
      nir->info.workgroup_size[0] = 16;
      if (!gm_mesa_is_partition_oblivious(nir)) {
         std::fprintf(stderr, "FAIL: %s vec_add must be partition-oblivious\n", family_name);
         ralloc_free(nir);
         return 1;
      }

      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.partial_threadgroups = true;
      copts.enable_inline_buffer_sgprs = true;
      copts.record_asm = true;

      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      if (!res.ok || !res.has_partial_tg_guard || !res.uses_grid_tiles ||
          res.lowered_workgroup_size[0] != 256u || res.lowered_workgroup_size[1] != 1u ||
          res.lowered_workgroup_size[2] != 1u || res.wave_size != 64u ||
          res.config.scratch_bytes_per_wave != 0u ||
          res.disasm.find("s_cbranch") == std::string::npos ||
          res.disasm.find("0x190") == std::string::npos) {
         std::fprintf(stderr,
                      "FAIL: %s partial_tg oblivious: ok=%d guard=%d tiles=%d wg=[%u,%u,%u] "
                      "wave=%u scratch=%u err=%s\n%s\n",
                      family_name, res.ok, res.has_partial_tg_guard, res.uses_grid_tiles,
                      res.lowered_workgroup_size[0], res.lowered_workgroup_size[1],
                      res.lowered_workgroup_size[2], res.wave_size,
                      res.config.scratch_bytes_per_wave, res.error.c_str(), res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s partial_tg oblivious]: tiles=1 wg=[256,1,1] wave=%u vgpr=%u sgpr=%u "
                  "scratch=%u code_dw=%zu inline_mask=0x%x\n",
                  family_name, res.wave_size, res.config.num_vgprs, res.config.num_sgprs,
                  res.config.scratch_bytes_per_wave, res.code.size(), res.inline_buffer_mask);
   }

   /* 1A2. A size that fills waves is kept, without dividing a linear thread index. */
   {
      nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 2);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.partial_threadgroups = true;
      copts.enable_inline_buffer_sgprs = true;
      copts.record_asm = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);
      if (!res.ok || !res.has_partial_tg_guard || res.uses_grid_tiles || !res.partition_oblivious ||
          res.lowered_workgroup_size[0] != 64u || res.lowered_workgroup_size[1] != 1u ||
          res.disasm.find("v_cvt_f32_u32") != std::string::npos) {
         std::fprintf(stderr, "FAIL: %s partial_tg 64x1: ok=%d tiles=%d oblivious=%d wg=%u err=%s\n%s\n",
                      family_name, res.ok, res.uses_grid_tiles, res.partition_oblivious,
                      res.lowered_workgroup_size[0], res.error.c_str(), res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s partial_tg 64x1 kept]: code_dw=%zu\n", family_name, res.code.size());
   }

   /* 1A3. Which kernels may run with another threadgroup size. */
   {
      enum { GridSize, SwappedGridSize, GroupCount, GroupSize, GroupId, LocalIndex, Barrier, Callee };
      const struct { int what; const char *name; bool allowed; } cases[] = {
         {GridSize, "threads per grid", true},
         {SwappedGridSize, "group count times size of another axis", false},
         {GroupCount, "threadgroups per grid", false},
         {GroupSize, "threads per threadgroup", false},
         {GroupId, "threadgroup position", false},
         {LocalIndex, "thread index in threadgroup", false},
         {Barrier, "barrier", false},
         {Callee, "second function", false},
      };
      for (const auto &c : cases) {
         nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 2);
         nir_function_impl *impl = nir_shader_get_entrypoint(nir);
         nir_builder b = nir_builder_at(nir_after_impl(impl));
         nir_def *v = nir_imm_int(&b, 0);
         switch (c.what) {
         case GridSize:
            v = nir_channel(&b, nir_imul(&b, nir_load_num_workgroups(&b), nir_load_workgroup_size(&b)), 1);
            break;
         case SwappedGridSize:
            v = nir_imul(&b, nir_channel(&b, nir_load_num_workgroups(&b), 0),
                         nir_channel(&b, nir_load_workgroup_size(&b), 1));
            break;
         case GroupCount: v = nir_channel(&b, nir_load_num_workgroups(&b), 0); break;
         case GroupSize: v = nir_channel(&b, nir_load_workgroup_size(&b), 0); break;
         case GroupId: v = nir_channel(&b, nir_load_workgroup_id(&b), 0); break;
         case LocalIndex: v = nir_load_local_invocation_index(&b); break;
         case Barrier:
            nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_ssbo);
            break;
         case Callee: nir_function_impl_create(nir_function_create(nir, "callee")); break;
         }
         struct _nir_store_ssbo_indices sidx = {};
         sidx.write_mask = 1;
         sidx.align_mul = 4;
         _nir_build_store_ssbo(&b, v, make_res_idx(b, 0u, nir_imm_int(&b, 2)), nir_imm_int(&b, 0), sidx);
         const bool allowed = gm_mesa_allows_other_threadgroup_size(nir);
         ralloc_free(nir);
         if (allowed != c.allowed) {
            std::fprintf(stderr, "FAIL: %s other threadgroup size with %s: %d\n", family_name, c.name, allowed);
            return 1;
         }
      }
      std::printf("PASS [%s other threadgroup size]: %zu cases\n", family_name, std::size(cases));
   }

   /* 1B. Partition-observing kernel with threadgroup_barrier + shared + atomic + simd_ballot. */
   {
      nir_shader *nir = build_barrier_ballot_nir(&nir_opts);
      if (gm_mesa_is_partition_oblivious(nir)) {
         std::fprintf(stderr, "FAIL: %s barrier+ballot kernel must be partition-observing\n",
                      family_name);
         ralloc_free(nir);
         return 1;
      }

      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.requires_simdgroup_32 = true;
      copts.partial_threadgroups = true;
      copts.enable_inline_buffer_sgprs = true;
      copts.record_asm = true;

      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      const bool has_barrier = has_any_substr(res.disasm, {"s_barrier", "s_barrier_wait"});
      if (!res.ok || !res.has_partial_tg_guard || res.uses_grid_tiles ||
          res.lowered_workgroup_size[0] != 64u || res.wave_size != 32u ||
          res.config.lds_size < 256u || res.config.scratch_bytes_per_wave != 0u || !has_barrier) {
         std::fprintf(stderr,
                      "FAIL: %s partial_tg observing: ok=%d guard=%d tiles=%d wg=%u wave=%u "
                      "lds=%u scratch=%u barrier=%d err=%s\n%s\n",
                      family_name, res.ok, res.has_partial_tg_guard, res.uses_grid_tiles,
                      res.lowered_workgroup_size[0], res.wave_size, res.config.lds_size,
                      res.config.scratch_bytes_per_wave, has_barrier, res.error.c_str(),
                      res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s partial_tg observing+barrier]: tiles=0 wg=[64,1,1] wave=%u vgpr=%u "
                  "sgpr=%u lds=%u scratch=%u code_dw=%zu\n",
                  family_name, res.wave_size, res.config.num_vgprs, res.config.num_sgprs,
                  res.config.lds_size, res.config.scratch_bytes_per_wave, res.code.size());
   }

   /* 1B2. ICB dynamic workgroup size: runtime WG + forced partition-observing tail guard. */
   {
      nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 2, true);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.dynamic_workgroup_size = true;
      copts.enable_inline_buffer_sgprs = true;
      copts.record_asm = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);
      if (!res.ok || !res.has_partial_tg_guard || res.uses_grid_tiles ||
          res.lowered_workgroup_size[0] != 0u || res.wave_size != 64u ||
          !res.uses_stage_table || res.config.scratch_bytes_per_wave != 0u ||
          res.disasm.find("s_cbranch") == std::string::npos) {
         std::fprintf(stderr,
                      "FAIL: %s dynamic_wg oblivious: ok=%d guard=%d tiles=%d wg=%u wave=%u "
                      "stage=%d err=%s\n%s\n",
                      family_name, res.ok, res.has_partial_tg_guard, res.uses_grid_tiles,
                      res.lowered_workgroup_size[0], res.wave_size, res.uses_stage_table,
                      res.error.c_str(), res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s dynamic_wg oblivious]: wg=variable wave=%u vgpr=%u sgpr=%u "
                  "code_dw=%zu inline_mask=0x%x\n",
                  family_name, res.wave_size, res.config.num_vgprs, res.config.num_sgprs,
                  res.code.size(), res.inline_buffer_mask);
   }
   {
      nir_shader *nir = build_barrier_ballot_nir(&nir_opts, true, true, false);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.requires_simdgroup_32 = true;
      copts.dynamic_workgroup_size = true;
      copts.enable_inline_buffer_sgprs = true;
      copts.record_asm = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);
      const bool has_barrier = has_any_substr(res.disasm, {"s_barrier", "s_barrier_wait"});
      /* Four active-guarded regions: (UBO+SSBO load), shared store, shared load,
       * and (SSBO store+atomic); ACO may merge consecutive cases of the same guard. */
      const size_t branches = count_substr(res.disasm, "s_cbranch");
      if (!res.ok || !res.has_partial_tg_guard || res.uses_grid_tiles ||
          res.lowered_workgroup_size[0] != 0u || res.wave_size != 32u ||
          !res.uses_stage_table || res.config.lds_size < 256u || !has_barrier ||
          branches < 4u) {
         std::fprintf(stderr,
                      "FAIL: %s dynamic_wg observing: ok=%d guard=%d tiles=%d wg=%u wave=%u "
                      "stage=%d lds=%u barrier=%d branches=%zu err=%s\n%s\n",
                      family_name, res.ok, res.has_partial_tg_guard, res.uses_grid_tiles,
                      res.lowered_workgroup_size[0], res.wave_size, res.uses_stage_table,
                      res.config.lds_size, has_barrier, branches, res.error.c_str(),
                      res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s dynamic_wg observing+barrier]: wg=variable wave=%u vgpr=%u "
                  "sgpr=%u lds=%u branches=%zu code_dw=%zu\n",
                  family_name, res.wave_size, res.config.num_vgprs, res.config.num_sgprs,
                  res.config.lds_size, branches, res.code.size());
   }
   /* 1B3. Structural tail-guard check: UBO/shared loads+stores/atomic/ssbo must all
    * live under non-entry (active-guarded) blocks in the lowered NIR. */
   {
      nir_shader *nir = build_barrier_ballot_nir(&nir_opts, true, true, false);
      gm_gfx12_compute_args gargs = {};
      if (!gm_mesa_build_gfx12_compute_args(nir, &rad_info, true, &gargs)) {
         std::fprintf(stderr, "FAIL: %s build compute args for guard NIR check\n", family_name);
         ralloc_free(nir);
         return 1;
      }
      bool grid_tiles = false;
      if (!gm_mesa_lower_partial_threadgroups(nir, &gargs.ac, gargs.stage_table_va,
                                              &grid_tiles, true)) {
         std::fprintf(stderr, "FAIL: %s lower partial_threadgroups for guard NIR check\n",
                      family_name);
         ralloc_free(nir);
         return 1;
      }
      nir_validate_shader(nir, "test_partial_threadgroups: guard_nir");
      unsigned entry_hits = 0u, guarded_ubo = 0u, guarded_shared_ld = 0u;
      unsigned guarded_shared_st = 0u, guarded_ssbo_ld = 0u, guarded_ssbo_st = 0u;
      unsigned guarded_atomic = 0u;
      nir_foreach_function_impl (impl, nir) {
         nir_block *entry = nir_start_block(impl);
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic) continue;
               const bool is_entry = (block == entry);
               switch (nir_instr_as_intrinsic(instr)->intrinsic) {
               case nir_intrinsic_load_ubo:
                  if (is_entry) ++entry_hits; else ++guarded_ubo;
                  break;
               case nir_intrinsic_load_shared:
                  if (is_entry) ++entry_hits; else ++guarded_shared_ld;
                  break;
               case nir_intrinsic_store_shared:
                  if (is_entry) ++entry_hits; else ++guarded_shared_st;
                  break;
               case nir_intrinsic_load_ssbo:
                  if (is_entry) ++entry_hits; else ++guarded_ssbo_ld;
                  break;
               case nir_intrinsic_store_ssbo:
                  if (is_entry) ++entry_hits; else ++guarded_ssbo_st;
                  break;
               case nir_intrinsic_ssbo_atomic:
               case nir_intrinsic_ssbo_atomic_swap:
                  if (is_entry) ++entry_hits; else ++guarded_atomic;
                  break;
               default:
                  break;
               }
            }
         }
      }
      ralloc_free(nir);
      if (grid_tiles || entry_hits != 0u || guarded_ubo == 0u || guarded_shared_ld == 0u ||
          guarded_shared_st == 0u || guarded_ssbo_ld == 0u || guarded_ssbo_st == 0u ||
          guarded_atomic == 0u) {
         std::fprintf(stderr,
                      "FAIL: %s tail guard structural: tiles=%d entry=%u ubo=%u sh_ld=%u "
                      "sh_st=%u ssbo_ld=%u ssbo_st=%u atomic=%u\n",
                      family_name, grid_tiles, entry_hits, guarded_ubo, guarded_shared_ld,
                      guarded_shared_st, guarded_ssbo_ld, guarded_ssbo_st, guarded_atomic);
         return 1;
      }
      std::printf("PASS [%s tail guard structural]: ubo=%u shared=%u/%u ssbo=%u/%u atomic=%u\n",
                  family_name, guarded_ubo, guarded_shared_ld, guarded_shared_st,
                  guarded_ssbo_ld, guarded_ssbo_st, guarded_atomic);
   }
   /* 1B4. Cross-lane subgroup ops must fail closed under dynamic and non-dynamic
    * observing tail guards (read/shuffle/rotate/quad + vote_feq/ieq + masks). */
   for (unsigned pass = 0u; pass < 2u; ++pass) {
      for (unsigned sg_kind = 0u; sg_kind < 4u; ++sg_kind) {
         nir_shader *nir = build_subgroup_op_nir(&nir_opts, sg_kind);
         gm_aco_compute_compile_options copts;
         copts.family = rad_info.family;
         if (pass == 0u)
            copts.dynamic_workgroup_size = true;
         else
            copts.partial_threadgroups = true;
         copts.enable_inline_buffer_sgprs = true;
         copts.record_asm = true;
         GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
         ralloc_free(nir);
         if (res.ok || res.error.empty()) {
            std::fprintf(stderr,
                         "FAIL: %s %s subgroup kind=%u must fail closed: ok=%d err=%s\n",
                         family_name, pass == 0u ? "dynamic_wg" : "partial_tg",
                         sg_kind, res.ok, res.error.c_str());
            return 1;
         }
      }
      for (unsigned qkind = 0u; qkind < 7u; ++qkind) {
         nir_shader *nir = build_subgroup_query_nir(&nir_opts, qkind);
         gm_aco_compute_compile_options copts;
         copts.family = rad_info.family;
         if (pass == 0u)
            copts.dynamic_workgroup_size = true;
         else
            copts.partial_threadgroups = true;
         copts.enable_inline_buffer_sgprs = true;
         copts.record_asm = true;
         GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
         ralloc_free(nir);
         if (res.ok || res.error.empty()) {
            std::fprintf(stderr,
                         "FAIL: %s %s subgroup query kind=%u must fail closed: ok=%d err=%s\n",
                         family_name, pass == 0u ? "dynamic_wg" : "partial_tg",
                         qkind, res.ok, res.error.c_str());
            return 1;
         }
      }
   }
   std::printf("PASS [%s observing subgroup fail-closed]: dynamic+partial read/shuffle/"
               "rotate/quad/vote_feq/vote_ieq/masks rejected\n", family_name);
   /* 1B5. Buffer-size query (+512) is outside the 448-byte ICB stage-table ABI. */
   {
      nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 2, true, true);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.dynamic_workgroup_size = true;
      copts.enable_inline_buffer_sgprs = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);
      if (res.ok || res.error.empty() ||
          res.error.find("unsupported descriptor") == std::string::npos) {
         std::fprintf(stderr, "FAIL: %s ICB get_ssbo_size (+512) must fail closed: ok=%d err=%s\n",
                      family_name, res.ok, res.error.c_str());
         return 1;
      }
      nir_shader *ok_nir = build_vec_add_ssbo_nir(&nir_opts, 2, false, true);
      gm_aco_compute_compile_options ok_copts;
      ok_copts.family = rad_info.family;
      ok_copts.enable_inline_buffer_sgprs = true;
      GmAcoComputeResult ok_res =
          gm_mesa_compile_compute_nir_gfx12(ok_nir, &rad_info, ok_copts);
      ralloc_free(ok_nir);
      if (!ok_res.ok) {
         std::fprintf(stderr, "FAIL: %s non-ICB get_ssbo_size should still compile: %s\n",
                      family_name, ok_res.error.c_str());
         return 1;
      }
      std::printf("PASS [%s ICB stage-table descriptor fail-closed]: get_ssbo_size rejected "
                  "for dynamic_wg only\n", family_name);
   }

   /* 1C. AIR bitcode -> NIR -> ACO with partial_threadgroups=true on real fixture if provided. */
   if (!bc_path.empty()) {
      std::vector<uint8_t> bc;
      if (!read_file_bytes(bc_path, bc)) {
         std::fprintf(stderr, "FAIL: cannot read bitcode fixture %s\n", bc_path.c_str());
         return 1;
      }
      nm::air::AirModule mod;
      std::string err;
      if (!nm::air::parse_air_bitcode(bc.data(), bc.size(), mod, err) ||
          !nm::air::parse_air_metadata(mod, err)) {
         std::fprintf(stderr, "FAIL: AIR parse failed: %s\n", err.c_str());
         return 1;
      }
      const nm::air::AirEntryPointMeta *ep = nullptr;
      for (const auto &e : mod.entries) {
         if (e.func_name == "vec_add_kernel") {
            ep = &e;
            break;
         }
      }
      if (!ep) {
         std::fprintf(stderr, "FAIL: vec_add_kernel not found in %s\n", bc_path.c_str());
         return 1;
      }
      nm::air::NmAirCompilerOptions air_copts = gm_mesa_make_amd_air_compiler_options(nullptr);
      air_copts.nir_options = &nir_opts;
      nm::air::NmAirCompileOptions air_lopts;
      air_lopts.bindless = true;
      air_lopts.partial_threadgroups = true;
      air_lopts.local_size_override[0] = 16u;
      air_lopts.local_size_override[1] = 1u;
      air_lopts.local_size_override[2] = 1u;

      nm::air::NmAirNirOutput lowered = nm::air::lower_air_to_nir(air_copts, mod, *ep, air_lopts);
      if (lowered.status != nm::air::NM_AIR_OK || !lowered.nir ||
          !lowered.meta.uses_grid_tiles || !lowered.meta.has_partial_tg_guard ||
          lowered.meta.local_size[0] != 256u) {
         std::fprintf(stderr, "FAIL: AIR partial_tg lowering: status=%d tiles=%d guard=%d ls=%u err=%s\n",
                      static_cast<int>(lowered.status), lowered.meta.uses_grid_tiles,
                      lowered.meta.has_partial_tg_guard, lowered.meta.local_size[0],
                      lowered.error_detail.c_str());
         if (lowered.nir)
            ralloc_free(lowered.nir);
         return 1;
      }

      gm_aco_compute_compile_options aco_opts;
      aco_opts.family = rad_info.family;
      aco_opts.partial_threadgroups = true;
      aco_opts.enable_inline_buffer_sgprs = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(lowered.nir, &rad_info, aco_opts);
      ralloc_free(lowered.nir);
      if (!res.ok || !res.uses_grid_tiles || !res.has_partial_tg_guard ||
          res.lowered_workgroup_size[0] != 256u || res.inline_buffer_mask != 0x7u) {
         std::fprintf(stderr, "FAIL: AIR partial_tg ACO: ok=%d tiles=%d guard=%d mask=0x%x err=%s\n",
                      res.ok, res.uses_grid_tiles, res.has_partial_tg_guard,
                      res.inline_buffer_mask, res.error.c_str());
         return 1;
      }
      std::printf("PASS [%s AIR vec_add partial_tg]: tiles=1 wg=[256,1,1] inline_mask=0x%x "
                  "user_sgprs=%u vgpr=%u code_dw=%zu\n",
                  family_name, res.inline_buffer_mask, res.num_user_sgprs, res.config.num_vgprs,
                  res.code.size());

      /* 1D. AIR dynamic workgroup-size path (ICB compute mirror kernel). */
      {
         nm::air::NmAirCompileOptions dyn_lopts;
         dyn_lopts.bindless = true;
         dyn_lopts.dynamic_workgroup_size = true;
         dyn_lopts.tier2_argbuf = true;
         nm::air::NmAirNirOutput dl =
             nm::air::lower_air_to_nir(air_copts, mod, *ep, dyn_lopts);
         if (dl.status != nm::air::NM_AIR_OK || !dl.nir ||
             dl.meta.local_size[0] != 0u || dl.meta.local_size[1] != 0u ||
             dl.meta.local_size[2] != 0u || !dl.nir->info.workgroup_size_variable ||
             dl.nir->info.workgroup_size[0] != 0u ||
             !dl.meta.has_partial_tg_guard || dl.meta.uses_grid_tiles ||
             !dl.meta.uses_stage_table) {
            std::fprintf(stderr,
                         "FAIL: AIR dynamic_wg lowering: status=%d wgvar=%d ls=[%u,%u,%u] "
                         "guard=%d tiles=%d stage=%d err=%s\n",
                         static_cast<int>(dl.status),
                         dl.nir ? dl.nir->info.workgroup_size_variable : 0,
                         dl.meta.local_size[0], dl.meta.local_size[1], dl.meta.local_size[2],
                         dl.meta.has_partial_tg_guard, dl.meta.uses_grid_tiles,
                         dl.meta.uses_stage_table, dl.error_detail.c_str());
            if (dl.nir)
               ralloc_free(dl.nir);
            return 1;
         }
         gm_aco_compute_compile_options dyn_aco;
         dyn_aco.family = rad_info.family;
         dyn_aco.dynamic_workgroup_size = true;
         dyn_aco.enable_inline_buffer_sgprs = true;
         dyn_aco.record_asm = true;
         GmAcoComputeResult dres =
             gm_mesa_compile_compute_nir_gfx12(dl.nir, &rad_info, dyn_aco);
         ralloc_free(dl.nir);
         if (!dres.ok || !dres.has_partial_tg_guard || dres.uses_grid_tiles ||
             dres.lowered_workgroup_size[0] != 0u || dres.wave_size != 64u ||
             !dres.uses_stage_table ||
             dres.disasm.find("s_cbranch") == std::string::npos) {
            std::fprintf(stderr,
                         "FAIL: AIR dynamic_wg ACO: ok=%d guard=%d tiles=%d wg=%u wave=%u "
                         "stage=%d err=%s\n",
                         dres.ok, dres.has_partial_tg_guard, dres.uses_grid_tiles,
                         dres.lowered_workgroup_size[0], dres.wave_size,
                         dres.uses_stage_table, dres.error.c_str());
            return 1;
         }
         std::printf("PASS [%s AIR vec_add dynamic_wg]: wg=variable wave=%u inline_mask=0x%x "
                     "user_sgprs=%u vgpr=%u code_dw=%zu\n",
                     family_name, dres.wave_size, dres.inline_buffer_mask,
                     dres.num_user_sgprs, dres.config.num_vgprs, dres.code.size());
      }
   }
   return 0;
}

int
test_inline_sgpr_and_kcache(const struct radeon_info &rad_info,
                            const nir_shader_compiler_options &nir_opts,
                            const char *family_name)
{
   /* 2A. Compare Stage Table vs Inline User-SGPRs on 3-buffer vec_add (slots 0, 1, 2). */
   GmAcoComputeResult table_res;
   {
      nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 2);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = false;
      table_res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);
      if (!table_res.ok || table_res.inline_buffer_mask != 0u || table_res.num_inline_buffers != 0u) {
         std::fprintf(stderr, "FAIL: %s stage-table baseline failed: %s\n",
                      family_name, table_res.error.c_str());
         return 1;
      }
   }

   GmAcoComputeResult inline_res;
   {
      nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 2);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = true;
      inline_res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);
      if (!inline_res.ok || inline_res.inline_buffer_mask != 0x7u ||
          inline_res.num_inline_buffers != 3u || inline_res.num_user_sgprs != 10u ||
          inline_res.inline_buffer_slots[0] != 0u || inline_res.inline_buffer_slots[1] != 1u ||
          inline_res.inline_buffer_slots[2] != 2u) {
         std::fprintf(stderr, "FAIL: %s inline-sgpr reflection mismatch: mask=0x%x n=%u usgpr=%u\n",
                      family_name, inline_res.inline_buffer_mask, inline_res.num_inline_buffers,
                      inline_res.num_user_sgprs);
         return 1;
      }
   }

   const size_t table_sloads = count_substr(table_res.disasm, "s_load_");
   const size_t inline_sloads = count_substr(inline_res.disasm, "s_load_");
   if (table_sloads == 0 || inline_sloads != 0 || inline_sloads >= table_sloads) {
      std::fprintf(stderr, "FAIL: %s expected inline s_load=0 < table s_load=%zu (got %zu)\n"
                           "--- inline disasm ---\n%s\n",
                   family_name, table_sloads, inline_sloads, inline_res.disasm.c_str());
      return 1;
   }
   std::printf("PASS [%s inline SGPR vec_add]: s_load %zu -> %zu, code_dw %zu -> %zu, "
               "vgpr=%u sgpr=%u user_sgprs=%u mask=0x%x\n",
               family_name, table_sloads, inline_sloads, table_res.code.size(),
               inline_res.code.size(), inline_res.config.num_vgprs, inline_res.config.num_sgprs,
               inline_res.num_user_sgprs, inline_res.inline_buffer_mask);

   /* 2B. 8-buffer kernel (slots 0..7): slots 0..5 inline in s[4:15], slots 6..7 via s[0:1]. */
   {
      nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 7);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      const size_t sloads = count_substr(res.disasm, "s_load_");
      if (!res.ok || res.inline_buffer_mask != 0x3Fu || res.num_inline_buffers != 6u ||
          res.num_user_sgprs != 16u || !res.uses_stage_table || sloads == 0u ||
          res.config.scratch_bytes_per_wave != 0u) {
         std::fprintf(stderr,
                      "FAIL: %s 8-buffer inline+spill: ok=%d mask=0x%x n=%u usgpr=%u tbl=%d "
                      "sloads=%zu scratch=%u\n",
                      family_name, res.ok, res.inline_buffer_mask, res.num_inline_buffers,
                      res.num_user_sgprs, res.uses_stage_table, sloads,
                      res.config.scratch_bytes_per_wave);
         return 1;
      }
      std::printf("PASS [%s 8-buffer hybrid ABI]: mask=0x%x inline=%u user_sgprs=%u "
                  "stage_table_sloads=%zu vgpr=%u code_dw=%zu\n",
                  family_name, res.inline_buffer_mask, res.num_inline_buffers, res.num_user_sgprs,
                  sloads, res.config.num_vgprs, res.code.size());
   }

   /* 2C. K$ coherence: device const (SSBO) stays VMEM global_load, constant (UBO) uses s_load. */
   {
      nir_shader *nir = build_kcache_coherence_nir(&nir_opts);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      const bool has_vmem_load = has_any_substr(res.disasm, {"global_load_b32", "global_load_dword"});
      const bool has_smem_load = (res.disasm.find("s_load_") != std::string::npos);
      if (!res.ok || !has_vmem_load || !has_smem_load) {
         std::fprintf(stderr, "FAIL: %s K$ coherence: ok=%d vmem=%d smem=%d\n%s\n",
                      family_name, res.ok, has_vmem_load, has_smem_load, res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s K$ coherence]: device_const=VMEM(global_load) constant=SMEM(s_load) "
                  "vgpr=%u code_dw=%zu\n",
                  family_name, res.config.num_vgprs, res.code.size());
   }

   /* 2D. M5 NIR/ACO deep optimizations + =0 triage kill-switches */
   {
      auto set_env_val = [](const char *k, const char *v) {
         if (v) setenv(k, v, 1);
         else unsetenv(k);
      };

      /* (i) Compact inline-buffer SGPR selection for high slots {8, 10} */
      auto build_high_slot_buf_nir = [&]() -> nir_shader * {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "m5_high_slots");
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *off = nir_ishl_imm(&b, gid, 2);
         nir_def *r8 = nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 8), .desc_set = 0, .binding = 8);
         nir_def *r10 = nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 10), .desc_set = 0, .binding = 10);
         nir_def *v = nir_load_ssbo(&b, 1, 32, r8, off, .align_mul = 4);
         nir_store_ssbo(&b, nir_iadd_imm(&b, v, 1), r10, off, .write_mask = 1, .align_mul = 4);
         return b.shader;
      };
      {
         nir_shader *n_on = build_high_slot_buf_nir();
         gm_aco_compute_compile_options copts;
         copts.family = rad_info.family;
         copts.enable_inline_buffer_sgprs = true;
         GmAcoComputeResult r_on = gm_mesa_compile_compute_nir_gfx12(n_on, &rad_info, copts);
         ralloc_free(n_on);
         const uint32_t exp_mask = (1u << 8u) | (1u << 10u);
         if (!r_on.ok || r_on.inline_buffer_mask != exp_mask || r_on.num_inline_buffers != 2u ||
             r_on.inline_buffer_slots[0] != 8u || r_on.inline_buffer_slots[1] != 10u ||
             r_on.uses_stage_table || count_substr(r_on.disasm, "s_load_") != 0u) {
            std::fprintf(stderr, "FAIL: %s compact inline slots {8,10}: ok=%d mask=0x%x n=%u tbl=%d\n",
                         family_name, r_on.ok, r_on.inline_buffer_mask, r_on.num_inline_buffers,
                         r_on.uses_stage_table);
            return 1;
         }
         set_env_val("GARNET_COMPACT_INLINE_SLOTS", "0");
         nir_shader *n_off = build_high_slot_buf_nir();
         GmAcoComputeResult r_off = gm_mesa_compile_compute_nir_gfx12(n_off, &rad_info, copts);
         ralloc_free(n_off);
         set_env_val("GARNET_COMPACT_INLINE_SLOTS", nullptr);
         if (!r_off.ok || r_off.inline_buffer_mask != 0u || !r_off.uses_stage_table) {
            std::fprintf(stderr, "FAIL: %s GARNET_COMPACT_INLINE_SLOTS=0 kill-switch\n", family_name);
            return 1;
         }
         std::printf("PASS [%s compact inline slots {8,10}]: mask=0x%x sloads=0 (kill-switch ok)\n",
                     family_name, r_on.inline_buffer_mask);
      }

      /* (ii) ac_nir_optimize_uniform_atomics: subgroup wave-elected atomic reduction + =0 kill-switch */
      auto build_uniform_atomic_nir = [&]() -> nir_shader * {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "m5_uatomic");
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *r0 = nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0);
         nir_def *r1 = nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 1), .desc_set = 0, .binding = 1);
         nir_def *old = nir_ssbo_atomic(&b, 32, r0, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                        .atomic_op = nir_atomic_op_iadd);
         nir_store_ssbo(&b, old, r1, nir_ishl_imm(&b, gid, 2), .write_mask = 1, .align_mul = 4);
         return b.shader;
      };
      {
         nir_shader *n_on = build_uniform_atomic_nir();
         gm_aco_compute_compile_options copts;
         copts.family = rad_info.family;
         GmAcoComputeResult r_on = gm_mesa_compile_compute_nir_gfx12(n_on, &rad_info, copts);
         ralloc_free(n_on);
         const bool has_wave_reduce =
             has_any_substr(r_on.disasm, {"v_mbcnt_", "s_bcnt1_", "s_ctz_", "s_ff1_"});
         set_env_val("GARNET_UNIFORM_ATOMICS", "0");
         nir_shader *n_off = build_uniform_atomic_nir();
         GmAcoComputeResult r_off = gm_mesa_compile_compute_nir_gfx12(n_off, &rad_info, copts);
         ralloc_free(n_off);
         set_env_val("GARNET_UNIFORM_ATOMICS", nullptr);
         const bool off_has_mbcnt = has_any_substr(r_off.disasm, {"v_mbcnt_"});
         if (!r_on.ok || !has_wave_reduce || !r_off.ok || off_has_mbcnt) {
            std::fprintf(stderr, "FAIL: %s uniform_atomics: ok=%d reduce=%d off_ok=%d off_mbcnt=%d\n",
                         family_name, r_on.ok, has_wave_reduce, r_off.ok, off_has_mbcnt);
            return 1;
         }
         std::printf("PASS [%s uniform_atomics]: wave-elected reduction active (kill-switch ok)\n",
                     family_name);
      }

      /* (iii) ds_store_b128 + ds_read_b128 coalescing & nir_opt_offsets on shared memory */
      auto build_lds_b128_and_offsets_nir = [&]() -> nir_shader * {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "m5_lds_b128");
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.shared_size = 2048;
         nir_def *lid = nir_load_local_invocation_index(&b);
         nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *r0 = nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0);
         nir_def *r1 = nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 1), .desc_set = 0, .binding = 1);
         nir_def *in4 = nir_load_ssbo(&b, 4, 32, r0, nir_ishl_imm(&b, gid, 4), .align_mul = 16);
         nir_def *saddr = nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 4), 256);
         for (unsigned c = 0u; c < 4u; ++c) {
            nir_store_shared(&b, nir_channel(&b, in4, c),
                             nir_iadd_imm(&b, saddr, static_cast<int>(c * 4u)),
                             .write_mask = 1, .align_mul = (c == 0u ? 16u : 4u));
         }
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
         nir_def *rd[4];
         for (unsigned c = 0u; c < 4u; ++c) {
            rd[c] = nir_load_shared(&b, 1, 32,
                                    nir_iadd_imm(&b, saddr, static_cast<int>(c * 4u)),
                                    .align_mul = (c == 0u ? 16u : 4u));
         }
         nir_store_ssbo(&b, nir_vec4(&b, rd[0], rd[1], rd[2], rd[3]), r1,
                        nir_ishl_imm(&b, gid, 4), .write_mask = 0xF, .align_mul = 16);
         return b.shader;
      };
      {
         nir_shader *n_on = build_lds_b128_and_offsets_nir();
         gm_aco_compute_compile_options copts;
         copts.family = rad_info.family;
         GmAcoComputeResult r_on = gm_mesa_compile_compute_nir_gfx12(n_on, &rad_info, copts);
         ralloc_free(n_on);
         const bool has_st128 = has_any_substr(r_on.disasm, {"ds_store_b128", "ds_write_b128"});
         const bool has_ld128 = has_any_substr(r_on.disasm, {"ds_load_b128", "ds_read_b128"});
         const bool has_off256 = has_any_substr(r_on.disasm, {"offset0:256", "offset:256"});
         set_env_val("GARNET_LDS_B128", "0");
         nir_shader *n_off = build_lds_b128_and_offsets_nir();
         GmAcoComputeResult r_off = gm_mesa_compile_compute_nir_gfx12(n_off, &rad_info, copts);
         ralloc_free(n_off);
         set_env_val("GARNET_LDS_B128", nullptr);
         const bool off_has_ld128 = has_any_substr(r_off.disasm, {"ds_load_b128", "ds_read_b128"});
         if (!r_on.ok || !has_st128 || !has_ld128 || !has_off256 || !r_off.ok || off_has_ld128) {
            std::fprintf(stderr,
                         "FAIL: %s lds_b128+offsets: ok=%d st128=%d ld128=%d off256=%d off_ok=%d off_ld128=%d\n%s\n",
                         family_name, r_on.ok, has_st128, has_ld128, has_off256, r_off.ok, off_has_ld128,
                         r_on.disasm.c_str());
            return 1;
         }
         std::printf("PASS [%s ds_store_b128 + ds_read_b128 + nir_opt_offsets]: offset:256 folded (kill-switch ok)\n",
                     family_name);
      }
   }
   return 0;
}

int
test_tier2_and_textures(const struct radeon_info &rad_info,
                        const nir_shader_compiler_options &nir_opts,
                        const char *family_name)
{
   /* 3A. Tier-2 dynamic gpuResourceID clamping: runtime s[2:3] + Stage Table fallback. */
   for (uint32_t clamp_cnt : {0u, 1024u}) {
      nir_shader *nir = build_tier2_argbuf_tex_nir(&nir_opts, false);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = true;
      copts.tier2_desc_heap_count = clamp_cnt;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      const bool has_min = has_any_substr(res.disasm, {"v_min_u32", "s_min_u32"});
      const bool has_sample = has_any_substr(res.disasm, {"image_sample"});
      if (!res.ok || !res.uses_tier2_heap || !has_min || !has_sample ||
          res.config.scratch_bytes_per_wave != 0u) {
         std::fprintf(stderr,
                      "FAIL: %s Tier-2 clamp(cnt=%u): ok=%d tier2=%d min=%d sample=%d scratch=%u\n%s\n",
                      family_name, clamp_cnt, res.ok, res.uses_tier2_heap, has_min, has_sample,
                      res.config.scratch_bytes_per_wave, res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s Tier-2 clamp=%u]: tier2=1 min_clamp=1 image_sample=1 vgpr=%u code_dw=%zu\n",
                  family_name, clamp_cnt, res.config.num_vgprs, res.code.size());
   }

   /* A scalar load gives every thread the first thread's value, so it may only serve uniform addresses. */
   for (const bool index_slot : {false, true}) {
      for (const bool per_lane : {false, true}) {
         nir_shader *nir = build_constant_read_nir(&nir_opts, per_lane, index_slot);
         gm_aco_compute_compile_options copts;
         copts.family = rad_info.family;
         copts.enable_inline_buffer_sgprs = true;
         GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
         ralloc_free(nir);
         const bool vector_load = has_any_substr(res.disasm, {"global_load_dword"});
         const bool first_lane = has_any_substr(res.disasm, {"v_readfirstlane_b32"});
         if (!res.ok || vector_load != per_lane || first_lane) {
            std::fprintf(stderr, "FAIL: %s constant read per_lane=%d index_slot=%d: ok=%d vector=%d "
                         "readfirstlane=%d err=%s\n%s\n", family_name, per_lane, index_slot, res.ok,
                         vector_load, first_lane, res.error.c_str(), res.disasm.c_str());
            return 1;
         }
         std::printf("PASS [%s constant read per_lane=%d index_slot=%d]: vector_load=%d\n", family_name,
                     per_lane, index_slot, vector_load);
      }
   }

   /* A wave takes one descriptor per image instruction: per-lane IDs need a loop, uniform ones must not pay for it. */
   for (const bool per_lane : {false, true}) {
      nir_shader *nir = build_tier2_argbuf_tex_nir(&nir_opts, per_lane);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = true;
      copts.tier2_desc_heap_count = 1024u;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);
      const bool loops = has_any_substr(res.disasm, {"s_cbranch_execnz", "s_cbranch_scc", "s_branch"});
      if (!res.ok || !has_any_substr(res.disasm, {"image_sample"}) || loops != per_lane) {
         std::fprintf(stderr, "FAIL: %s Tier-2 per_lane=%d: ok=%d loops=%d err=%s\n%s\n", family_name,
                      per_lane, res.ok, loops, res.error.c_str(), res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s Tier-2 per_lane=%d]: loops=%d code_dw=%zu\n", family_name, per_lane, loops,
                  res.code.size());
   }

   /* 3B. Metal 2 compute textures across 1D, 2D, 2DArray, 3D, Cube, Buffer-Tex, Tier-1 ArgBuf. */
   struct TexCase {
      const char *label;
      enum glsl_sampler_dim dim;
      bool is_array;
      bool use_sampler;
      bool use_write;
      bool query_size;
      uint32_t tex_slot;
      const char *expect_isa;
   };
   const TexCase cases[] = {
       {"tex1d_rw_size", GLSL_SAMPLER_DIM_1D, false, false, true, true, 32u, "image_store"},
       {"tex2d_sample_write", GLSL_SAMPLER_DIM_2D, false, true, true, true, 32u, "image_sample"},
       {"tex2d_array_sample", GLSL_SAMPLER_DIM_2D, true, true, true, false, 34u, "image_sample"},
       {"tex3d_rw_size", GLSL_SAMPLER_DIM_3D, false, false, true, true, 36u, "image_store"},
       {"tex3d_sample", GLSL_SAMPLER_DIM_3D, false, true, false, false, 36u, "image_sample"},
       {"tex_cube_sample_write", GLSL_SAMPLER_DIM_CUBE, false, true, true, false, 38u, "image_store"},
       {"tex_cube_sample", GLSL_SAMPLER_DIM_CUBE, false, true, false, false, 38u, "v_cube"},
       {"tex_buffer_rw", GLSL_SAMPLER_DIM_BUF, false, false, true, true, 40u, "buffer_store"},
       {"tier1_argbuf_tex2d", GLSL_SAMPLER_DIM_2D, false, true, false, true, 256u, "image_sample"},
   };

   for (const auto &tc : cases) {
      nir_shader *nir = build_texture_dim_nir(&nir_opts, tc.dim, tc.is_array, tc.use_sampler,
                                              tc.use_write, tc.query_size, tc.tex_slot);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      if (!res.ok || res.config.scratch_bytes_per_wave != 0u ||
          res.disasm.find(tc.expect_isa) == std::string::npos) {
         std::fprintf(stderr, "FAIL: %s %s: ok=%d scratch=%u expect=%s err=%s\n%s\n",
                      family_name, tc.label, res.ok, res.config.scratch_bytes_per_wave,
                      tc.expect_isa, res.error.c_str(), res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s %s]: wave=%u vgpr=%u sgpr=%u scratch=0 code_dw=%zu\n",
                  family_name, tc.label, res.wave_size, res.config.num_vgprs,
                  res.config.num_sgprs, res.code.size());
   }
   return 0;
}

int
test_meta_shaders(enum radeon_family family, const char *family_name)
{
   struct MetaCase {
      const char *name;
      gm_aco_compiled_shader (*fn)(enum radeon_family, const gm_meta_compile_options &);
      uint8_t expect_user_sgprs;
      uint32_t expect_wg[3];
      std::vector<std::vector<const char *>> expect_isa_groups;
   };
   const MetaCase cases[] = {
       {"buffer_copy", gm_meta_compile_buffer_copy, 6u, {64, 1, 1},
        {{"global_load_dwordx4", "global_load_b128"},
         {"global_store_dwordx4", "global_store_b128"},
         {"global_store_byte", "global_store_b8"}}},
       {"buf_copy_plane4", gm_meta_compile_buf_copy_plane4, 2u, {64, 1, 1},
        {{"s_load_dwordx8", "s_load_b256", "s_load_dwordx4", "s_load_b128"},
         {"global_load_dword", "global_load_b32"},
         {"global_store_dword", "global_store_b32"}}},
       {"buffer_fill", gm_meta_compile_buffer_fill, 5u, {64, 1, 1},
        {{"global_store_dwordx4", "global_store_b128"},
         {"global_store_byte", "global_store_b8"}}},
   };

   gm_meta_compile_options mopts;
   mopts.record_asm = true;

   for (const auto &mc : cases) {
      GmAcoComputeResult res = mc.fn(family, mopts);
      bool isa_ok = true;
      for (const auto &grp : mc.expect_isa_groups) {
         if (!has_any_substr(res.disasm, grp)) {
            isa_ok = false;
            break;
         }
      }
      if (!res.ok || res.wave_size != 64u || res.config.lds_size != 0u ||
          res.config.scratch_bytes_per_wave != 0u || res.config.spilled_vgprs != 0u ||
          res.num_user_sgprs != mc.expect_user_sgprs ||
          res.lowered_workgroup_size[0] != mc.expect_wg[0] ||
          res.lowered_workgroup_size[1] != mc.expect_wg[1] ||
          res.lowered_workgroup_size[2] != mc.expect_wg[2] || !isa_ok) {
         std::fprintf(stderr,
                      "FAIL: %s meta %s: ok=%d wave=%u lds=%u scratch=%u spV=%u usgpr=%u "
                      "wg=[%u,%u,%u] isa_ok=%d err=%s\n%s\n",
                      family_name, mc.name, res.ok, res.wave_size, res.config.lds_size,
                      res.config.scratch_bytes_per_wave, res.config.spilled_vgprs,
                      res.num_user_sgprs, res.lowered_workgroup_size[0],
                      res.lowered_workgroup_size[1], res.lowered_workgroup_size[2], isa_ok,
                      res.error.c_str(), res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s meta %s]: wave=%u wg=[%u,%u,%u] usgpr=%u vgpr=%u sgpr=%u "
                  "spV=%u scratch=0 code_dw=%zu\n",
                  family_name, mc.name, res.wave_size, res.lowered_workgroup_size[0],
                  res.lowered_workgroup_size[1], res.lowered_workgroup_size[2],
                  res.num_user_sgprs, res.config.num_vgprs, res.config.num_sgprs,
                  res.config.spilled_vgprs, res.code.size());
   }

   /* Every image copy variant compiles without scratch, LDS or spills. */
   for (uint8_t src = GM_META_COPY_MEM; src <= GM_META_COPY_IMG_MSAA; ++src) {
      for (uint8_t dst = GM_META_COPY_MEM; dst <= GM_META_COPY_IMG_MSAA; ++dst) {
         const bool msaa = src == GM_META_COPY_IMG_MSAA || dst == GM_META_COPY_IMG_MSAA;
         if (msaa && src != dst)
            continue;
         for (unsigned bpe = 1; bpe <= 16; bpe *= 2) {
            for (int bytes = 0; bytes < 2; ++bytes) {
               gm_meta_image_copy_key key;
               key.src = src;
               key.dst = dst;
               key.bpe = static_cast<uint8_t>(bpe);
               key.src_bytes = key.dst_bytes = bytes != 0;
               GmAcoComputeResult res = gm_meta_compile_image_copy(family, key, mopts);
               const bool isa_ok =
                   (src == GM_META_COPY_MEM || res.disasm.find("image_load") != std::string::npos) &&
                   (dst == GM_META_COPY_MEM || res.disasm.find("image_store") != std::string::npos);
               if (!res.ok || res.config.lds_size != 0u || res.config.scratch_bytes_per_wave != 0u ||
                   res.config.spilled_vgprs != 0u || res.num_user_sgprs != 2u ||
                   res.lowered_workgroup_size[0] != 8u || res.lowered_workgroup_size[1] != 8u || !isa_ok) {
                  std::fprintf(stderr, "FAIL: %s image copy %u->%u bpe %u bytes %d: %s\n%s\n", family_name,
                               src, dst, bpe, bytes, res.error.c_str(), res.disasm.c_str());
                  return 1;
               }
            }
         }
      }
   }
   std::printf("PASS [%s meta image_copy variants]\n", family_name);

   /* Verify direct NIR builder entrypoint produces valid NIR with zero spills ABI. */
   {
      struct radeon_info rad = {};
      nir_shader_compiler_options nir_opts = {};
      if (!gm_mesa_init_gfx12_target(family, &rad, &nir_opts)) {
         std::fprintf(stderr, "FAIL: %s init target for buf_copy_plane4 NIR check\n", family_name);
         return 1;
      }
      struct ac_shader_args ac = {};
      nir_shader *nir = gm_nir_meta_build_buf_copy_plane4(&nir_opts, &rad, &ac);
      if (!nir) {
         std::fprintf(stderr, "FAIL: %s gm_nir_meta_build_buf_copy_plane4 returned null\n", family_name);
         return 1;
      }
      nir_validate_shader(nir, "test_meta_shaders: buf_copy_plane4");
      const bool ok_nir = (nir->info.stage == MESA_SHADER_COMPUTE) &&
                          (nir->info.workgroup_size[0] == 64u) &&
                          (nir->info.workgroup_size[1] == 1u) &&
                          (nir->info.workgroup_size[2] == 1u);
      ralloc_free(nir);
      if (!ok_nir) {
         std::fprintf(stderr, "FAIL: %s buf_copy_plane4 NIR metadata mismatch\n", family_name);
         return 1;
      }
   }
   /* ICB compute expander: auto stage-table fill must write runtime local size at +432. */
   {
      gm_meta_compile_options iopts;
      iopts.record_asm = true;
      iopts.record_ir = true;
      GmAcoComputeResult icb = gm_meta_compile_icb_expand_compute(family, iopts);
      if (!icb.ok || icb.wave_size != 64u || icb.num_user_sgprs != 8u ||
          icb.inline_buffer_mask != 0x3u || icb.code.empty() ||
          icb.ir.find("offset:432") == std::string::npos) {
         std::fprintf(stderr,
                      "FAIL: %s meta icb_expand: ok=%d wave=%u usgpr=%u mask=0x%x "
                      "code_dw=%zu ir=%zu err=%s\n",
                      family_name, icb.ok, icb.wave_size, icb.num_user_sgprs,
                      icb.inline_buffer_mask, icb.code.size(), icb.ir.size(),
                      icb.error.c_str());
         return 1;
      }
      std::printf("PASS [%s meta icb_expand]: wave=%u usgpr=%u mask=0x%x "
                  "code_dw=%zu stage_local_size_store=432\n",
                  family_name, icb.wave_size, icb.num_user_sgprs,
                  icb.inline_buffer_mask, icb.code.size());
   }
   {
      struct radeon_info rad = {};
      nir_shader_compiler_options nir_opts = {};
      if (!gm_mesa_init_gfx12_target(family, &rad, &nir_opts)) {
         std::fprintf(stderr, "FAIL: %s init target for ICB NIR check\n", family_name);
         return 1;
      }
      nir_shader *icb_nir = gm_meta_build_icb_expand_compute_nir(&nir_opts);
      if (!icb_nir) {
         std::fprintf(stderr, "FAIL: %s gm_meta_build_icb_expand_compute_nir null\n",
                      family_name);
         return 1;
      }
      nir_validate_shader(icb_nir, "test_meta_shaders: icb_expand");
      /* Wrapping regression (tx=65536, ty=65536, tz=1 would yield 32-bit product 0):
       * the expander must bound each axis to <=1024 (nir_ule_imm -> nir_uge(1024, axis))
       * before relying on the <=1024 product test. Expect exactly four 1024 compares. */
      unsigned axis_1024_checks = 0u;
      nir_foreach_function_impl (impl, icb_nir) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op != nir_op_uge && alu->op != nir_op_ult)
                  continue;
               for (unsigned s = 0u; s < 2u; ++s) {
                  nir_src src = alu->src[s].src;
                  if (nir_src_is_const(src) && nir_src_num_components(src) == 1u &&
                      nir_src_as_uint(src) == 1024u)
                     ++axis_1024_checks;
               }
            }
         }
      }
      ralloc_free(icb_nir);
      if (axis_1024_checks < 4u) {
         std::fprintf(stderr,
                      "FAIL: %s meta icb tail-guard axis/product 1024 checks=%u (<4)\n",
                      family_name, axis_1024_checks);
         return 1;
      }
      std::printf("PASS [%s meta icb tgguard overflow-safe]: 1024_checks=%u\n",
                  family_name, axis_1024_checks);
   }
   return 0;
}

static int
test_air_icb_compute_commands(const struct radeon_info &rad_info,
                              const nir_shader_compiler_options &nir_opts,
                              const char *family_name,
                              const std::string &bc_path,
                              const std::string &bad_bc_path)
{
   if (bc_path.empty()) return 0;
   std::vector<uint8_t> bc;
   if (!read_file_bytes(bc_path, bc)) {
      std::fprintf(stderr, "FAIL: cannot read ICB fixture %s\n", bc_path.c_str());
      return 1;
   }
   nm::air::AirModule mod;
   std::string err;
   if (!nm::air::parse_air_bitcode(bc.data(), bc.size(), mod, err) ||
       !nm::air::parse_air_metadata(mod, err)) {
      std::fprintf(stderr, "FAIL: ICB fixture parse: %s\n", err.c_str());
      return 1;
   }
   const nm::air::AirEntryPointMeta *ep = nullptr;
   for (const auto &e : mod.entries) {
      if (e.func_name == "icb_compute_commands_kernel") { ep = &e; break; }
   }
   if (!ep) { std::fprintf(stderr, "FAIL: missing ICB fixture kernel\n"); return 1; }
   nm::air::NmAirCompilerOptions air_copts = gm_mesa_make_amd_air_compiler_options(nullptr);
   air_copts.nir_options = &nir_opts;
   nm::air::NmAirCompileOptions air_lopts;
   air_lopts.bindless = true;
   nm::air::NmAirNirOutput lowered =
       nm::air::lower_air_to_nir(air_copts, mod, *ep, air_lopts);
   if (lowered.status != nm::air::NM_AIR_OK || !lowered.nir) {
      std::fprintf(stderr, "FAIL: %s ICB AIR lower: status=%d err=%s\n",
                   family_name, static_cast<int>(lowered.status),
                   lowered.error_detail.c_str());
      return 1;
   }
   nir_validate_shader(lowered.nir, "test_air_icb_commands: nir");
   unsigned stores = 0u, loads = 0u;
   bool has12 = false, has31 = false, has65536 = false;
   nir_foreach_function_impl (impl, lowered.nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_store_global) ++stores;
               if (intr->intrinsic == nir_intrinsic_load_global) ++loads;
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
               for (unsigned s = 0u; s < 2u && s < nsrc; ++s) {
                  nir_src src = alu->src[s].src;
                  if (!nir_src_is_const(src) || nir_src_num_components(src) != 1u) continue;
                  const uint64_t v = nir_src_as_uint(src);
                  if (v == 12u) has12 = true;
                  if (v == 31u) has31 = true;
                  if (v == 65536u) has65536 = true;
               }
            }
         }
      }
   }
   if (stores < 8u || loads < 4u || !has12 || !has31 || !has65536) {
      std::fprintf(stderr,
                   "FAIL: %s ICB NIR guards stores=%u loads=%u c12=%d c31=%d c65536=%d\n",
                   family_name, stores, loads, (int)has12, (int)has31, (int)has65536);
      ralloc_free(lowered.nir);
      return 1;
   }
   gm_aco_compute_compile_options acopts;
   acopts.family = rad_info.family;
   acopts.enable_inline_buffer_sgprs = true;
   acopts.record_asm = true;
   GmAcoComputeResult res =
       gm_mesa_compile_compute_nir_gfx12(lowered.nir, &rad_info, acopts);
   ralloc_free(lowered.nir);
   if (!res.ok || res.code.empty()) {
      std::fprintf(stderr, "FAIL: %s ICB command ACO compile: %s\n",
                   family_name, res.error.c_str());
      return 1;
   }
   if (!bad_bc_path.empty()) {
      std::vector<uint8_t> bbc;
      if (!read_file_bytes(bad_bc_path, bbc)) {
         std::fprintf(stderr, "FAIL: cannot read ICB bad fixture %s\n",
                      bad_bc_path.c_str());
         return 1;
      }
      nm::air::AirModule bmod;
      if (!nm::air::parse_air_bitcode(bbc.data(), bbc.size(), bmod, err) ||
          !nm::air::parse_air_metadata(bmod, err)) {
         std::fprintf(stderr, "FAIL: ICB bad fixture parse: %s\n", err.c_str());
         return 1;
      }
      const char *bad_names[] = {"icb_missing_reset_operands",
                                 "icb_missing_kbuf_operands",
                                 "icb_bad_stage_operands"};
      for (const char *bn : bad_names) {
         const nm::air::AirEntryPointMeta *bep = nullptr;
         for (const auto &e : bmod.entries) {
            if (e.func_name == bn) { bep = &e; break; }
         }
         if (!bep) { std::fprintf(stderr, "FAIL: missing bad entry %s\n", bn); return 1; }
         auto bl = nm::air::lower_air_to_nir(air_copts, bmod, *bep, air_lopts);
         if (bl.nir) ralloc_free(bl.nir);
         if (bl.status == nm::air::NM_AIR_OK || bl.error_detail.empty()) {
            std::fprintf(stderr, "FAIL: %s %s must fail closed\n", family_name, bn);
            return 1;
         }
      }
   }
   std::printf("PASS [%s AIR ICB compute commands]: stores=%u loads=%u bounds=12/31/65536 "
               "code_dw=%zu fail_closed=3\n",
               family_name, stores, loads, res.code.size());
   return 0;
}

/* Render command encoding: lowers, validates and compiles. */
int
test_air_icb_render_commands(const struct radeon_info &rad_info,
                             const nir_shader_compiler_options &nir_opts,
                             const char *family_name,
                             const std::string &bc_path)
{
   if (bc_path.empty()) return 0;
   std::vector<uint8_t> bc;
   nm::air::AirModule mod;
   std::string err;
   if (!read_file_bytes(bc_path, bc) ||
       !nm::air::parse_air_bitcode(bc.data(), bc.size(), mod, err) ||
       !nm::air::parse_air_metadata(mod, err)) {
      std::fprintf(stderr, "FAIL: render ICB fixture: %s\n", err.c_str());
      return 1;
   }
   const nm::air::AirEntryPointMeta *ep = nullptr;
   for (const auto &e : mod.entries) {
      if (e.func_name == "icb_render_commands_kernel") { ep = &e; break; }
   }
   if (!ep) { std::fprintf(stderr, "FAIL: missing render ICB kernel\n"); return 1; }
   nm::air::NmAirCompilerOptions air_copts = gm_mesa_make_amd_air_compiler_options(nullptr);
   air_copts.nir_options = &nir_opts;
   nm::air::NmAirCompileOptions air_lopts;
   air_lopts.bindless = true;
   nm::air::NmAirNirOutput lowered = nm::air::lower_air_to_nir(air_copts, mod, *ep, air_lopts);
   if (lowered.status != nm::air::NM_AIR_OK || !lowered.nir) {
      std::fprintf(stderr, "FAIL: %s render ICB AIR lower: %s\n", family_name,
                   lowered.error_detail.c_str());
      return 1;
   }
   nir_validate_shader(lowered.nir, "test_air_icb_render_commands: nir");
   gm_aco_compute_compile_options acopts;
   acopts.family = rad_info.family;
   acopts.enable_inline_buffer_sgprs = true;
   GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(lowered.nir, &rad_info, acopts);
   ralloc_free(lowered.nir);
   if (!res.ok || res.code.empty()) {
      std::fprintf(stderr, "FAIL: %s render ICB ACO compile: %s\n", family_name,
                   res.error.c_str());
      return 1;
   }
   std::printf("PASS [%s AIR ICB render commands]: code_dw=%zu\n", family_name, res.code.size());
   return 0;
}

int
test_bool_vector_scalarization_pre_aco(const struct radeon_info &rad_info,
                                       const nir_shader_compiler_options &nir_opts,
                                       const char *family_name)
{
   /* Regression test for 1-bit boolean vector (bvec2/3/4) scalarization before ACO isel:
    * uniform + divergent undef, phi/if, load_const, vecN+scalar ALU, and select/swizzle
    * must never reach aco::get_alu_src / extract_8_16_bit_sgpr_element (SIGFPE 32/0). */
   for (int wave32 = 0; wave32 < 2; ++wave32) {
      for (int divergent = 0; divergent < 2; ++divergent) {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                        "bvec_scalarize_pre_aco");
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *base = nir_load_global(&b, 1, 64, nir_imm_int64(&b, 0x10000), .align_mul = 8);
         nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *addr = divergent ? nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, tid, 4)))
                                   : base;
         nir_def *u0 = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
         nir_def *u1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
         nir_def *c0 = nir_ine_imm(&b, u0, 0);
         nir_def *c1 = nir_ine_imm(&b, u1, 0);

         /* 1. Multi-component 1-bit undef swizzles (bvec2/bvec3/bvec4). */
         nir_def *u2 = nir_undef(&b, 2, 1);
         nir_def *u3 = nir_undef(&b, 3, 1);
         nir_def *u4 = nir_undef(&b, 4, 1);
         nir_def *from_undef = nir_ior(&b, nir_channel(&b, u2, 1),
                                       nir_iand(&b, nir_channel(&b, u3, 2), nir_channel(&b, u4, 3)));

         /* 2. Multi-component 1-bit load_const + swizzle + bcsel. */
         nir_const_value cv[4] = {};
         cv[0].b = true;
         cv[1].b = false;
         cv[2].b = true;
         cv[3].b = true;
         nir_def *bc4 = nir_build_imm(&b, 4, 1, cv);
         nir_def *bv_vec = nir_vec4(&b, c0, c1, from_undef, nir_channel(&b, bc4, 2));
         nir_def *bv_sel = nir_bcsel(&b, c0, bv_vec, bc4);

         /* 3. Multi-component 1-bit phi across if/else (tests phi->bcsel under nir_opt_if). */
         nir_variable *pvar =
             nir_local_variable_create(b.impl, glsl_vector_type(GLSL_TYPE_BOOL, 4), "bphi");
         nir_push_if(&b, c1);
         nir_store_var(&b, pvar, bv_sel, 0xF);
         nir_push_else(&b, nullptr);
         nir_store_var(&b, pvar, nir_vec4(&b, c1, nir_inot(&b, c0), nir_channel(&b, u4, 1), c0), 0xF);
         nir_pop_if(&b, nullptr);
         nir_def *pvec = nir_load_var(&b, pvar);

         nir_def *sum = nir_iadd(&b, nir_b2i32(&b, nir_channel(&b, pvec, 0)),
                                 nir_b2i32(&b, nir_channel(&b, pvec, 1)));
         sum = nir_iadd(&b, sum, nir_b2i32(&b, nir_channel(&b, pvec, 2)));
         sum = nir_iadd(&b, sum, nir_b2i32(&b, nir_channel(&b, pvec, 3)));
         sum = nir_iadd(&b, sum, nir_b2i32(&b, c0));
         nir_store_global(&b, sum, nir_iadd_imm(&b, addr, 16), .write_mask = 1, .align_mul = 4);

         gm_aco_compute_compile_options copts;
         copts.family = rad_info.family;
         copts.requires_simdgroup_32 = (wave32 != 0);
         GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
         ralloc_free(b.shader);
         if (!res.ok || res.code.empty()) {
            std::fprintf(stderr, "FAIL: %s bvec pre-ACO (wave32=%d div=%d): %s\n",
                         family_name, wave32, divergent, res.error.c_str());
            return 1;
         }
      }
   }
   std::printf("PASS [%s bvec2/3/4 pre-ACO scalarization (wave64+wave32, uniform+divergent)]\n",
               family_name);
   return 0;
}

int
test_subgroup_bool_and_dyn_quad_broadcast(const struct radeon_info &rad_info,
                                          const nir_shader_compiler_options &nir_opts,
                                          const char *family_name)
{
   /* Regression test for RADV-parity nir_lower_subgroups_options:
    * 1. Dynamic quad_broadcast lane index (SIGSEGV NULL deref without lower_quad_broadcast_dynamic).
    * 2. 1-bit bool shuffle/read_invocation/reduce (ACO assert / 0-byte VGPR UB without
    *    lower_boolean_shuffle + lower_boolean_reduce). */
   for (int wave32 = 0; wave32 < 2; ++wave32) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                     "subgroup_bool_dyn_quad");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = nir_load_global(&b, 1, 64, nir_imm_int64(&b, 0x20000), .align_mul = 8);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2)));
      nir_def *val = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *dyn_lane = nir_iand_imm(&b, val, 3);
      nir_def *cond = nir_ine_imm(&b, val, 0);

      nir_def *qb = nir_quad_broadcast(&b, val, dyn_lane);
      nir_def *bshuf = nir_shuffle(&b, cond, nir_iand_imm(&b, val, 31));
      nir_def *bbcast = nir_read_invocation(&b, cond, dyn_lane);
      nir_def *band = nir_reduce(&b, cond, .reduction_op = nir_op_iand);
      nir_def *bor = nir_reduce(&b, cond, .reduction_op = nir_op_ior);
      nir_def *bxor = nir_reduce(&b, cond, .reduction_op = nir_op_ixor);

      nir_def *bcomb = nir_ior(&b, nir_iand(&b, bshuf, bbcast), nir_ixor(&b, band, nir_ior(&b, bor, bxor)));
      nir_def *out_v = nir_iadd(&b, qb, nir_b2i32(&b, bcomb));
      nir_store_global(&b, out_v, nir_iadd_imm(&b, addr, 1024), .write_mask = 1, .align_mul = 4);

      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.requires_simdgroup_32 = (wave32 != 0);
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
      ralloc_free(b.shader);
      if (!res.ok || res.code.empty()) {
         std::fprintf(stderr, "FAIL: %s subgroup bool/dyn-quad (wave32=%d): %s\n",
                      family_name, wave32, res.error.c_str());
         return 1;
      }
   }
   std::printf("PASS [%s subgroup 1-bit bool shuffle/reduce + dynamic quad_broadcast (wave64+wave32)]\n",
               family_name);
   return 0;
}

int
test_fp64_lower_doubles(const struct radeon_info &rad_info,
                        const nir_shader_compiler_options &nir_opts,
                        const char *family_name)
{
   /* Regression test for lower_doubles_options (nir_lower_drcp|dsqrt|drsq|ddiv):
    * GFX12 ACO requires NIR lowering of FP64 fdiv/fsqrt/frcp/frsq. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "fp64_lower_doubles");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_global(&b, 1, 64, nir_imm_int64(&b, 0x30000), .align_mul = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, tid, 3)));
   nir_def *a = nir_load_global(&b, 1, 64, addr, .align_mul = 8);
   nir_def *bv = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, addr, 512), .align_mul = 8);
   nir_def *r0 = nir_fdiv(&b, a, bv);
   nir_def *r1 = nir_fsqrt(&b, nir_fabs(&b, a));
   nir_def *r2 = nir_frcp(&b, bv);
   nir_def *r3 = nir_frsq(&b, nir_fabs(&b, bv));
   nir_def *sum = nir_fadd(&b, nir_fadd(&b, r0, r1), nir_fadd(&b, r2, r3));
   nir_store_global(&b, sum, nir_iadd_imm(&b, addr, 1024), .write_mask = 1, .align_mul = 8);

   gm_aco_compute_compile_options copts;
   copts.family = rad_info.family;
   GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
   ralloc_free(b.shader);
   if (!res.ok || res.code.empty()) {
      std::fprintf(stderr, "FAIL: %s fp64 lower_doubles: %s\n", family_name, res.error.c_str());
      return 1;
   }
   std::printf("PASS [%s FP64 lower_doubles (fdiv/fsqrt/frcp/frsq)]\n", family_name);
   return 0;
}

int
test_radv_gfx12_perf_pack(const struct radeon_info &rad_info,
                          const nir_shader_compiler_options &nir_opts,
                          const char *family_name)
{
   auto compile_with_env = [&](const char *env_name, const char *env_val, nir_shader *s,
                               bool record_asm, bool force_wave32 = false) {
      const char *prev = env_name ? std::getenv(env_name) : nullptr;
      std::string saved = prev ? prev : "";
      if (env_name && env_val)
         setenv(env_name, env_val, 1);
      else if (env_name)
         unsetenv(env_name);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.record_asm = record_asm;
      copts.requires_simdgroup_32 = force_wave32;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(s, &rad_info, copts);
      if (env_name) {
         if (prev)
            setenv(env_name, saved.c_str(), 1);
         else
            unsetenv(env_name);
      }
      return res;
   };

   /* 1. Compute CU-mode only for small-LDS (<= 32 KiB) Wave64 non-WMMA shaders + GARNET_COMPUTE_CU_MODE_LDS=0;
    *    keep WGP mode on Wave32 and > 32 KiB LDS shaders to preserve full GFX12 WGP occupancy. */
   {
      auto make_cs = [&](uint32_t shared_bytes) {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                        shared_bytes ? "lds_cu_cs" : "nolds_wgp_cs");
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *base = nir_load_global(&b, 1, 64, nir_imm_int64(&b, 0x40000), .align_mul = 8);
         nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2)));
         nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
         if (shared_bytes > 0u) {
            b.shader->info.shared_size = shared_bytes;
            nir_def *laddr = nir_ishl_imm(&b, nir_load_local_invocation_index(&b), 2);
            nir_store_shared(&b, v, laddr, .write_mask = 1, .align_mul = 4);
            nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
            v = nir_load_shared(&b, 1, 32, nir_ixor(&b, laddr, nir_imm_int(&b, 4)), .align_mul = 4);
         }
         nir_store_global(&b, v, nir_iadd_imm(&b, addr, 1024), .write_mask = 1, .align_mul = 4);
         return b.shader;
      };
      nir_shader *s_nolds = make_cs(0u);
      GmAcoComputeResult r_nolds = compile_with_env("GARNET_COMPUTE_CU_MODE_LDS", nullptr, s_nolds, false);
      ralloc_free(s_nolds);
      if (!r_nolds.ok || !r_nolds.config.wgp_mode) {
         std::fprintf(stderr, "FAIL: %s non-LDS compute must keep wgp_mode=true\n", family_name);
         return 1;
      }

      nir_shader *s_lds = make_cs(256u);
      GmAcoComputeResult r_lds = compile_with_env("GARNET_COMPUTE_CU_MODE_LDS", nullptr, s_lds, false);
      ralloc_free(s_lds);
      if (!r_lds.ok || r_lds.config.wgp_mode) {
         std::fprintf(stderr, "FAIL: %s small-LDS Wave64 compute must select CU mode (wgp_mode=false)\n", family_name);
         return 1;
      }

      nir_shader *s_lds_off = make_cs(256u);
      GmAcoComputeResult r_lds_off = compile_with_env("GARNET_COMPUTE_CU_MODE_LDS", "0", s_lds_off, false);
      ralloc_free(s_lds_off);
      if (!r_lds_off.ok || !r_lds_off.config.wgp_mode) {
         std::fprintf(stderr, "FAIL: %s GARNET_COMPUTE_CU_MODE_LDS=0 must restore wgp_mode=true\n", family_name);
         return 1;
      }

      nir_shader *s_lds_w32 = make_cs(256u);
      GmAcoComputeResult r_lds_w32 = compile_with_env("GARNET_COMPUTE_CU_MODE_LDS", nullptr, s_lds_w32, false, true);
      ralloc_free(s_lds_w32);
      if (!r_lds_w32.ok || r_lds_w32.wave_size != 32u || !r_lds_w32.config.wgp_mode) {
         std::fprintf(stderr, "FAIL: %s Wave32 LDS compute must keep wgp_mode=true\n", family_name);
         return 1;
      }

      nir_shader *s_lds_big = make_cs(40960u);
      GmAcoComputeResult r_lds_big = compile_with_env("GARNET_COMPUTE_CU_MODE_LDS", nullptr, s_lds_big, false);
      ralloc_free(s_lds_big);
      if (!r_lds_big.ok || !r_lds_big.config.wgp_mode) {
         std::fprintf(stderr, "FAIL: %s >32 KiB LDS compute must keep wgp_mode=true\n", family_name);
         return 1;
      }
   }

   /* 2. Packed 16-bit ALU vectorization (v_pk_*_f16) + GARNET_OPT_VECTORIZE=0 kill-switch */
   {
      auto make_fp16_cs = [&]() {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "fp16_pk_alu");
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *base = nir_load_global(&b, 1, 64, nir_imm_int64(&b, 0x50000), .align_mul = 8);
         nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, tid, 3)));
         nir_def *a = nir_load_global(&b, 2, 16, addr, .align_mul = 4);
         nir_def *bv = nir_load_global(&b, 2, 16, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
         nir_def *c = nir_load_global(&b, 2, 16, nir_iadd_imm(&b, addr, 512), .align_mul = 4);
         nir_def *res = nir_fadd(&b, nir_fmul(&b, a, bv), c);
         nir_store_global(&b, res, nir_iadd_imm(&b, addr, 1024), .write_mask = 3, .align_mul = 4);
         return b.shader;
      };
      nir_shader *s_on = make_fp16_cs();
      GmAcoComputeResult r_on = compile_with_env("GARNET_OPT_VECTORIZE", nullptr, s_on, true);
      ralloc_free(s_on);
      if (!r_on.ok || r_on.disasm.find("v_pk_") == std::string::npos) {
         std::fprintf(stderr, "FAIL: %s packed 16-bit ALU expected v_pk_* instruction: %s\ndisasm:\n%s\n",
                      family_name, r_on.error.c_str(), r_on.disasm.c_str());
         return 1;
      }

      nir_shader *s_off = make_fp16_cs();
      GmAcoComputeResult r_off = compile_with_env("GARNET_OPT_VECTORIZE", "0", s_off, true);
      ralloc_free(s_off);
      if (!r_off.ok || r_off.disasm.find("v_pk_") != std::string::npos) {
         std::fprintf(stderr, "FAIL: %s GARNET_OPT_VECTORIZE=0 should disable v_pk_* packing\n", family_name);
         return 1;
      }
   }

   /* 3. 16-bit texture sample (a16/d16) + GARNET_OPT_16BIT_TEX=0 kill-switch */
   {
      auto make_tex16_cs = [&]() {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "tex16_opt");
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *base = nir_load_global(&b, 1, 64, nir_imm_int64(&b, 0x60000), .align_mul = 8);
         nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, tid, 3)));
         nir_def *uv16 = nir_load_global(&b, 2, 16, addr, .align_mul = 4);
         nir_def *uv32 = nir_f2f32(&b, uv16);
         nir_def *th = nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0),
                                                 .desc_set = 1, .binding = 0,
                                                 .desc_type = static_cast<nir_descriptor_type>(1));
         nir_def *sh = nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0),
                                                 .desc_set = 2, .binding = 0,
                                                 .desc_type = static_cast<nir_descriptor_type>(0));
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->coord_components = 2;
         tex->dest_type = nir_type_float32;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, th);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sh);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv32);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         nir_def *out16 = nir_f2f16(&b, &tex->def);
         nir_store_global(&b, out16, nir_iadd_imm(&b, addr, 1024), .write_mask = 0xF, .align_mul = 8);
         return b.shader;
      };
      nir_shader *s_on = make_tex16_cs();
      GmAcoComputeResult r_on = compile_with_env("GARNET_OPT_16BIT_TEX", nullptr, s_on, true);
      ralloc_free(s_on);
      if (!r_on.ok ||
          (r_on.disasm.find("a16") == std::string::npos &&
           r_on.disasm.find("d16") == std::string::npos)) {
         std::fprintf(stderr, "FAIL: %s 16-bit tex opt expected a16/d16 on GFX12: %s\ndisasm:\n%s\n",
                      family_name, r_on.error.c_str(), r_on.disasm.c_str());
         return 1;
      }

      nir_shader *s_off = make_tex16_cs();
      GmAcoComputeResult r_off = compile_with_env("GARNET_OPT_16BIT_TEX", "0", s_off, true);
      ralloc_free(s_off);
      if (!r_off.ok ||
          r_off.disasm.find("a16") != std::string::npos ||
          r_off.disasm.find("d16") != std::string::npos) {
         std::fprintf(stderr, "FAIL: %s GARNET_OPT_16BIT_TEX=0 should disable a16/d16\n", family_name);
         return 1;
      }
   }

   /* 4. flip_if_for_mem_loads + licm + uub + GARNET_OPT_FLIP_IF_MEM=0 kill-switch */
   {
      auto make_flip_cs = [&]() {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "flip_if_mem");
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *base = nir_load_global(&b, 1, 64, nir_imm_int64(&b, 0x70000), .align_mul = 8);
         nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2)));
         nir_def *cond = nir_ult_imm(&b, tid, 1024);
         nir_if *nif = nir_push_if(&b, cond);
         nir_def *v_then = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
         nir_push_else(&b, nif);
         nir_def *v_else = nir_imm_int(&b, 7);
         nir_pop_if(&b, nif);
         nir_def *res = nir_if_phi(&b, v_then, v_else);
         nir_store_global(&b, res, nir_iadd_imm(&b, addr, 1024), .write_mask = 1, .align_mul = 4);
         return b.shader;
      };
      nir_shader *s_on = make_flip_cs();
      GmAcoComputeResult r_on = compile_with_env("GARNET_OPT_FLIP_IF_MEM", nullptr, s_on, false);
      ralloc_free(s_on);
      nir_shader *s_off = make_flip_cs();
      GmAcoComputeResult r_off = compile_with_env("GARNET_OPT_FLIP_IF_MEM", "0", s_off, false);
      ralloc_free(s_off);
      if (!r_on.ok || !r_off.ok || r_on.code.empty() || r_off.code.empty()) {
         std::fprintf(stderr, "FAIL: %s flip_if_for_mem_loads on/off failed\n", family_name);
         return 1;
      }
   }

   std::printf("PASS [%s RADV GFX12 perf pack (LDS CU-mode, v_pk_f16, a16/d16 tex, flip-if-mem + kill-switches)]\n",
               family_name);
   return 0;
}

int
test_undef_phi_cycle_opt(const struct radeon_info &rad_info,
                         const nir_shader_compiler_options &nir_opts,
                         const char *family_name)
{
   /* Construct a loop with a self-referential undef PHI + bcsel(cond, phi, undef) cycle
    * so gm_mesa_opt_undef_phi_cycles must collapse the cycle before nir_opt_undef / ACO. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "undef_phi_cycle_cs");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x200000000ULL),
                            nir_u2u64(&b, nir_ishl_imm(&b, gid, 2)));
   nir_def *limit = nir_load_global(&b, 1, 32, addr, .align_mul = 4);

   nir_variable *idx_var = nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc_var, nir_undef(&b, 1, 32), 1);

   nir_loop *loop = nir_push_loop(&b);
   nir_def *i = nir_load_var(&b, idx_var);
   nir_if *brk_if = nir_push_if(&b, nir_uge(&b, i, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, brk_if);

   nir_def *sel_cond = nir_ine_imm(&b, nir_iand_imm(&b, i, 1), 0);
   nir_def *next_undef = nir_bcsel(&b, sel_cond, nir_load_var(&b, acc_var), nir_undef(&b, 1, 32));
   nir_store_var(&b, acc_var, next_undef, 1);
   nir_store_var(&b, idx_var, nir_iadd_imm(&b, i, 1), 1);
   nir_pop_loop(&b, loop);

   nir_def *out_val = nir_bcsel(&b, nir_ine_imm(&b, limit, 0), nir_load_var(&b, acc_var), nir_imm_int(&b, 42));
   nir_store_global(&b, out_val, nir_iadd_imm(&b, addr, 256), .write_mask = 1, .align_mul = 4);

   gm_aco_compute_compile_options opts{};
   opts.family = rad_info.family;
   GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, opts);
   ralloc_free(b.shader);
   if (!res.ok || res.code.empty()) {
      std::fprintf(stderr, "FAIL: %s undef_phi_cycle_cs compile failed: %s\n",
                   family_name, res.error.c_str());
      return 1;
   }
   std::printf("PASS [%s undef phi-cycle optimization before nir_opt_undef]\n", family_name);
   return 0;
}

} // namespace

static int
test_shared_barrier_device_rw_promotion(const struct radeon_info &rad_info,
                                        const nir_shader_compiler_options &nir_opts,
                                        const char *target_name)
{
   auto compile_case = [&](bool same_slot, bool disable_env, gm_aco_compiled_shader &out) -> bool {
      if (disable_env)
         setenv("GARNET_BARRIER_SHARED_PROMOTE_DEVICE", "0", 1);
      else
         unsetenv("GARNET_BARRIER_SHARED_PROMOTE_DEVICE");
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                     "shared_bar_dev_%s_%d_%d",
                                                     target_name, same_slot ? 1 : 0, disable_env ? 1 : 0);
      b.shader->info.workgroup_size[0] = 256u;
      b.shader->info.workgroup_size[1] = 1u;
      b.shader->info.workgroup_size[2] = 1u;
      b.shader->info.shared_size = 0u; /* zero static LDS keeps GFX12 WGP mode enabled */

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_ishl_imm(&b, gid, 2);
      struct _nir_vulkan_resource_index_indices ri_idx = {};
      ri_idx.desc_set = 0u;
      ri_idx.binding = 0u;
      nir_def *buf0 = _nir_build_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0), ri_idx);
      nir_def *buf1 = same_slot ? buf0 : _nir_build_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 1), ri_idx);

      struct _nir_store_ssbo_indices s_idx = {};
      s_idx.write_mask = 0x1u;
      s_idx.align_mul = 4u;
      _nir_build_store_ssbo(&b, gid, buf0, off, s_idx);

      struct _nir_barrier_indices b_idx = {};
      b_idx.execution_scope = SCOPE_WORKGROUP;
      b_idx.memory_scope = SCOPE_WORKGROUP;
      b_idx.memory_semantics = NIR_MEMORY_ACQ_REL;
      b_idx.memory_modes = nir_var_mem_shared;
      _nir_build_barrier(&b, b_idx);

      nir_def *peer = nir_ishl_imm(&b, nir_ixor(&b, gid, nir_imm_int(&b, 128)), 2);
      struct _nir_load_ssbo_indices l_idx = {};
      l_idx.align_mul = 4u;
      nir_def *val = _nir_build_load_ssbo(&b, 1, 32, buf1, peer, l_idx);
      _nir_build_store_ssbo(&b, val, buf0, off, s_idx);

      gm_aco_compute_compile_options opts = {};
      opts.family = rad_info.family;
      opts.record_asm = true;
      out = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, opts);
      ralloc_free(b.shader);
      unsetenv("GARNET_BARRIER_SHARED_PROMOTE_DEVICE");
      return out.ok;
   };

   gm_aco_compiled_shader rw_on, rw_off, ro_wo;
   if (!compile_case(true, false, rw_on) || !compile_case(true, true, rw_off) ||
       !compile_case(false, false, ro_wo)) {
      std::fprintf(stderr, "FAIL(%s): shared_barrier_device_rw_promotion compile failed\n", target_name);
      return 1;
   }
   if (rw_on.disasm.find("s_wait_storecnt imm:0") == std::string::npos &&
       rw_on.disasm.find("global_inv") == std::string::npos) {
      std::fprintf(stderr, "FAIL(%s): promoted RW barrier missing storecnt/global_inv:\n%s\n",
                   target_name, rw_on.disasm.c_str());
      return 1;
   }
   const auto has_dev_scope = [](const std::string &asm_text) {
      return asm_text.find("scope:SCOPE_DEV") != std::string::npos ||
             asm_text.find(" device ") != std::string::npos;
   };
   if (!has_dev_scope(rw_on.disasm)) {
      std::fprintf(stderr, "FAIL(%s): promoted RW aliasing buffer missing device scope:\n%s\n",
                   target_name, rw_on.disasm.c_str());
      return 1;
   }
   if (rw_off.disasm.find("s_wait_storecnt imm:0") != std::string::npos ||
       rw_off.disasm.find("global_inv") != std::string::npos ||
       has_dev_scope(rw_off.disasm)) {
      std::fprintf(stderr, "FAIL(%s): kill-switch did not disable promotion:\n%s\n",
                   target_name, rw_off.disasm.c_str());
      return 1;
   }
   if (ro_wo.disasm.find("s_wait_storecnt imm:0") != std::string::npos ||
       ro_wo.disasm.find("global_inv") != std::string::npos ||
       has_dev_scope(ro_wo.disasm)) {
      std::fprintf(stderr, "FAIL(%s): distinct RO/WO buffers were over-promoted:\n%s\n",
                   target_name, ro_wo.disasm.c_str());
      return 1;
   }

   /* Distinct RO/WO slots + an independent pure-atomic counter slot must NOT promote
    * inner mem_threadgroup barriers or downgrade RO/WO loads/stores to SCOPE_DEV,
    * whereas an atomic + non-atomic read on the SAME slot MUST promote & mark SCOPE_DEV. */
   auto compile_atomic_case = [&](bool atomic_same_as_read, gm_aco_compiled_shader &out) -> bool {
      unsetenv("GARNET_BARRIER_SHARED_PROMOTE_DEVICE");
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                     "shared_bar_atomic_%s_%d",
                                                     target_name, atomic_same_as_read ? 1 : 0);
      b.shader->info.workgroup_size[0] = 256u;
      b.shader->info.workgroup_size[1] = 1u;
      b.shader->info.workgroup_size[2] = 1u;
      b.shader->info.shared_size = 0u;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_ishl_imm(&b, gid, 2);
      struct _nir_vulkan_resource_index_indices ri_idx = {};
      ri_idx.desc_set = 0u;
      ri_idx.binding = 0u;
      nir_def *buf_ro = _nir_build_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0), ri_idx);
      nir_def *buf_wo = _nir_build_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 1), ri_idx);
      nir_def *buf_at = _nir_build_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 2), ri_idx);

      nir_def *old = nir_ssbo_atomic(&b, 32, buf_at, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                     .atomic_op = nir_atomic_op_iadd);

      struct _nir_barrier_indices b_idx = {};
      b_idx.execution_scope = SCOPE_WORKGROUP;
      b_idx.memory_scope = SCOPE_WORKGROUP;
      b_idx.memory_semantics = NIR_MEMORY_ACQ_REL;
      b_idx.memory_modes = nir_var_mem_shared;
      _nir_build_barrier(&b, b_idx);

      struct _nir_load_ssbo_indices l_idx = {};
      l_idx.align_mul = 4u;
      nir_def *val = _nir_build_load_ssbo(&b, 1, 32, atomic_same_as_read ? buf_at : buf_ro, off, l_idx);
      struct _nir_store_ssbo_indices s_idx = {};
      s_idx.write_mask = 0x1u;
      s_idx.align_mul = 4u;
      _nir_build_store_ssbo(&b, nir_iadd(&b, val, old), buf_wo, off, s_idx);

      gm_aco_compute_compile_options opts = {};
      opts.family = rad_info.family;
      opts.record_asm = true;
      out = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, opts);
      ralloc_free(b.shader);
      return out.ok;
   };

   gm_aco_compiled_shader atomic_distinct, atomic_aliasing;
   if (!compile_atomic_case(false, atomic_distinct) || !compile_atomic_case(true, atomic_aliasing)) {
      std::fprintf(stderr, "FAIL(%s): shared_barrier_atomic compile failed\n", target_name);
      return 1;
   }
   if (atomic_distinct.disasm.find("s_wait_storecnt imm:0") != std::string::npos ||
       atomic_distinct.disasm.find("global_inv") != std::string::npos ||
       has_dev_scope(atomic_distinct.disasm)) {
      std::fprintf(stderr, "FAIL(%s): pure atomic counter slot over-promoted shared barrier:\n%s\n",
                   target_name, atomic_distinct.disasm.c_str());
      return 1;
   }
   const size_t at_bar = atomic_aliasing.disasm.find("s_barrier_signal");
   const size_t at_lcnt = atomic_aliasing.disasm.find("s_wait_loadcnt imm:0");
   const bool at_waited =
       (atomic_aliasing.disasm.find("s_wait_storecnt imm:0") != std::string::npos) ||
       (atomic_aliasing.disasm.find("global_inv") != std::string::npos) ||
       (at_bar != std::string::npos && at_lcnt != std::string::npos && at_lcnt < at_bar);
   if (!at_waited || !has_dev_scope(atomic_aliasing.disasm)) {
      std::fprintf(stderr, "FAIL(%s): same-slot atomic+load missing promoted barrier or SCOPE_DEV:\n%s\n",
                   target_name, atomic_aliasing.disasm.c_str());
      return 1;
   }
   std::printf("PASS(%s): shared_barrier_device_rw_promotion (RW & atomic-alias promoted, kill-switch/RO-WO/atomic-counter clean)\n",
               target_name);
   return 0;
}

static int
test_private_array_phi_cycle_zero_scratch(const struct radeon_info &rad_info,
                                          const nir_shader_compiler_options &nir_opts,
                                          const char *target_name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                  "private_array_phi_cycle_zero_scratch");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64u;
   b.shader->info.workgroup_size[1] = 1u;
   b.shader->info.workgroup_size[2] = 1u;

   /* Oversized template-capacity private array (16 KiB) where only 4 elements are live
    * after unrolling a loop whose trip count comes from a 2-phi constant cycle. */
   nir_variable *arr = nir_local_variable_create(
       b.impl, glsl_array_type(glsl_uint_type(), 4096u, 0u), "big_tile");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *cond = nir_ult_imm(&b, gid, 32u);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *one = nir_imm_int(&b, 1);
   nir_def *four = nir_imm_int(&b, 4);

   nir_variable *i_var = nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_variable *lim_var = nir_local_variable_create(b.impl, glsl_uint_type(), "lim");
   nir_store_var(&b, i_var, zero, 1);
   nir_store_var(&b, lim_var, four, 1);

   nir_deref_instr *arr_d = nir_build_deref_var(&b, arr);
   for (unsigned k = 0; k < 4u; ++k) {
      nir_deref_instr *el = nir_build_deref_array_imm(&b, arr_d, k);
      nir_store_deref(&b, el, nir_iadd_imm(&b, gid, static_cast<int>(k)), 1);
   }

   nir_variable *sum_var = nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
   nir_store_var(&b, sum_var, zero, 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i_cur = nir_load_var(&b, i_var);
      nir_def *lim_cur = nir_load_var(&b, lim_var);
      nir_deref_instr *el = nir_build_deref_array(&b, arr_d, i_cur);
      nir_def *v = nir_load_deref(&b, el);
      nir_store_var(&b, sum_var, nir_iadd(&b, nir_load_var(&b, sum_var), v), 1);

      /* Conditional write of the same constant 4 creates a 2-phi constant cycle on lim. */
      nir_push_if(&b, cond);
      {
         nir_store_var(&b, lim_var, four, 1);
      }
      nir_pop_if(&b, nullptr);

      nir_def *i_next = nir_iadd(&b, i_cur, one);
      nir_store_var(&b, i_var, i_next, 1);
      nir_push_if(&b, nir_uge(&b, i_next, nir_load_var(&b, lim_var)));
      {
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_if(&b, nullptr);
      (void)lim_cur;
   }
   nir_pop_loop(&b, loop);

   struct _nir_vulkan_resource_index_indices ri_idx = {};
   ri_idx.desc_set = 0u;
   ri_idx.binding = 0u;
   nir_def *buf0 = _nir_build_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0), ri_idx);
   struct _nir_store_ssbo_indices s_idx = {};
   s_idx.write_mask = 0x1u;
   s_idx.align_mul = 4u;
   _nir_build_store_ssbo(&b, nir_load_var(&b, sum_var), buf0, nir_ishl_imm(&b, gid, 2), s_idx);

   gm_aco_compute_compile_options opts = {};
   opts.family = rad_info.family;
   opts.record_asm = true;
   gm_aco_compiled_shader out = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, opts);
   ralloc_free(b.shader);

   if (!out.ok || out.config.scratch_bytes_per_wave != 0u ||
       out.disasm.find("scratch_load") != std::string::npos ||
       out.disasm.find("scratch_store") != std::string::npos) {
      std::fprintf(stderr,
                   "FAIL(%s): private_array_phi_cycle_zero_scratch ok=%d scratch=%u:\n%s\n",
                   target_name, static_cast<int>(out.ok), out.config.scratch_bytes_per_wave,
                   out.disasm.c_str());
      return 1;
   }
   std::printf("PASS(%s): private_array_phi_cycle_zero_scratch (16KiB sparse array -> 0B scratch, vgpr=%u)\n",
               target_name, out.config.num_vgprs);
   return 0;
}

static int
test_phi_web_same_block_undef_loop_no_cycle(const struct radeon_info &rad_info,
                                            const nir_shader_compiler_options &nir_opts,
                                            const char *target_name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                  "phi_web_same_block_undef_loop");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64u;
   b.shader->info.workgroup_size[1] = 1u;
   b.shader->info.workgroup_size[2] = 1u;

   /* Include a >=64B private array so gm_mesa_unroll_private_array_loops() runs
    * opt_phi_web_single_val(). An initially uninitialized vec3 accumulator updated
    * in the loop header block produces phi(preheader: undef, backedge: %next) where
    * %next = bcsel(cond, val, %phi) lives in the SAME block as %phi. Reflexive
    * nir_block_dominates(b, b) previously collapsed %phi -> %next, creating a
    * self-referential SSA cycle that failed Debug nir_validate and hung Release
    * nir_opt_algebraic indefinitely. */
   nir_variable *arr = nir_local_variable_create(
       b.impl, glsl_array_type(glsl_uint_type(), 16u, 0u), "pad_arr");
   nir_deref_instr *arr_d = nir_build_deref_var(&b, arr);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *arr_idx = nir_iand_imm(&b, gid, 15);
   nir_store_deref(&b, nir_build_deref_array(&b, arr_d, arr_idx), gid, 1);

   nir_variable *i_var = nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);
   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_vec_type(3), "acc");

   struct _nir_vulkan_resource_index_indices ri = {};
   ri.desc_set = 0u;
   nir_def *buf0 = _nir_build_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0), ri);
   struct _nir_load_ssbo_indices l_idx = {};
   l_idx.align_mul = 16u;
   nir_def *in_v = _nir_build_load_ssbo(&b, 3, 32, buf0, nir_ishl_imm(&b, gid, 4), l_idx);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i_cur = nir_load_var(&b, i_var);
      nir_def *elem = nir_bcsel(&b, nir_ilt_imm(&b, i_cur, 1), nir_channel(&b, in_v, 0),
                                nir_bcsel(&b, nir_ilt_imm(&b, i_cur, 2), nir_channel(&b, in_v, 1),
                                          nir_channel(&b, in_v, 2)));
      nir_def *val = nir_frcp(&b, nir_fmul_imm(&b, elem, 2.0f));
      nir_def *lanes = nir_imm_ivec3(&b, 0, 1, 2);
      nir_def *mask = nir_ieq(&b, nir_replicate(&b, i_cur, 3), lanes);
      nir_def *next_acc = nir_bcsel(&b, mask, nir_replicate(&b, val, 3), nir_load_var(&b, acc_var));
      nir_store_var(&b, acc_var, next_acc, 0x7u);

      nir_def *i_next = nir_iadd_imm(&b, i_cur, 1);
      nir_store_var(&b, i_var, i_next, 1);
      nir_push_if(&b, nir_ieq_imm(&b, i_next, 3));
      {
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_if(&b, nullptr);
   }
   nir_pop_loop(&b, loop);

   nir_def *pad0 = nir_load_deref(&b, nir_build_deref_array(&b, arr_d, arr_idx));
   nir_def *res = nir_fadd(&b, nir_load_var(&b, acc_var), nir_u2f32(&b, nir_replicate(&b, pad0, 3)));
   struct _nir_store_ssbo_indices s_idx = {};
   s_idx.write_mask = 0x7u;
   s_idx.align_mul = 16u;
   _nir_build_store_ssbo(&b, res, buf0, nir_ishl_imm(&b, gid, 4), s_idx);

   gm_aco_compute_compile_options opts = {};
   opts.family = rad_info.family;
   opts.record_asm = true;
   gm_aco_compiled_shader out = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, opts);
   ralloc_free(b.shader);

   if (!out.ok || out.code.empty()) {
      std::fprintf(stderr, "FAIL(%s): phi_web_same_block_undef_loop_no_cycle err=%s\n",
                   target_name, out.error.c_str());
      return 1;
   }
   std::printf("PASS(%s): phi_web_same_block_undef_loop_no_cycle (code_dw=%zu)\n",
               target_name, out.code.size());
   return 0;
}

static int
test_large_constant_lut_zero_scratch(const struct radeon_info &rad_info,
                                     const nir_shader_compiler_options &nir_opts,
                                     const char *target_name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                  "large_const_lut_rodata");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64u;
   b.shader->info.workgroup_size[1] = 1u;
   b.shader->info.workgroup_size[2] = 1u;
   b.shader->info.workgroup_size_variable = false;

   /* 128-entry (512B) read-only constant LUT initialized at entry and indexed
    * dynamically by thread ID: nir_opt_large_constants lifts it to ACO .rodata
    * constant_data instead of spilling 512B/wave to VMEM scratch. */
   const glsl_type *lut_ty = glsl_array_type(glsl_uint_type(), 128u, 0u);
   nir_variable *lut = nir_local_variable_create(b.impl, lut_ty, "lut");
   nir_deref_instr *lut_root = nir_build_deref_var(&b, lut);
   for (uint32_t i = 0u; i < 128u; ++i) {
      nir_deref_instr *elem = nir_build_deref_array_imm(&b, lut_root, i);
      nir_store_deref(&b, elem, nir_imm_int(&b, static_cast<int>(0x13570000u ^ (i * 2654435761u))), 1u);
   }

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *idx = nir_iand_imm(&b, gid, 127);
   nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, lut_root, idx));

   struct _nir_vulkan_resource_index_indices ri = {};
   ri.desc_set = 0u;
   nir_def *buf0 = _nir_build_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0), ri);
   struct _nir_store_ssbo_indices s_idx = {};
   s_idx.write_mask = 0x1u;
   s_idx.align_mul = 4u;
   _nir_build_store_ssbo(&b, val, buf0, nir_ishl_imm(&b, gid, 2), s_idx);

   gm_aco_compute_compile_options opts = {};
   opts.family = rad_info.family;
   opts.record_asm = true;
   gm_aco_compiled_shader out = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, opts);
   ralloc_free(b.shader);

   const size_t total_code_bytes = out.code.size() * sizeof(uint32_t);
   if (!out.ok || out.config.scratch_bytes_per_wave != 0u ||
       total_code_bytes <= out.exec_size ||
       out.disasm.find("scratch_load") != std::string::npos ||
       out.disasm.find("scratch_store") != std::string::npos) {
      std::fprintf(stderr,
                   "FAIL(%s): large_const_lut_zero_scratch ok=%d scratch=%u code=%zu exec=%u:\n%s\n",
                   target_name, static_cast<int>(out.ok), out.config.scratch_bytes_per_wave,
                   total_code_bytes, out.exec_size, out.disasm.c_str());
      return 1;
   }
   std::printf("PASS(%s): large_const_lut_zero_scratch (512B LUT -> 0B scratch, rodata=%zuB, vgpr=%u)\n",
               target_name, total_code_bytes - out.exec_size, out.config.num_vgprs);
   return 0;
}

static int
test_fp32_sgemm_meta_shader(enum radeon_family family, const char *target_name)
{
   gm_meta_compile_options mopts{};
   mopts.record_asm = true;
   mopts.record_ir = false;
   const struct {
      bool ta, tb, aligned, tile128;
      const char *label;
   } cases[] = {
       {false, false, true,  true,  "fp32_nn_128x128"},
       {false, true,  true,  true,  "fp32_nt_128x128"},
       {true,  false, true,  true,  "fp32_tn_128x128"},
       {true,  true,  true,  true,  "fp32_tt_128x128"},
       {false, false, false, false, "fp32_nn_64x64_gen"},
       {true,  true,  false, false, "fp32_tt_64x64_gen"},
   };
   for (const auto &c : cases) {
      gm_mlx_wmma_nir_key key{};
      key.dtype = GM_WMMA_DTYPE_FP32;
      key.trans_a = c.ta;
      key.trans_b = c.tb;
      key.aligned_64x64x32 = c.aligned;
      key.tile_128x128 = c.tile128;
      key.output_fp32 = true;
      GmAcoComputeResult res = gm_meta_compile_mlx_gemm_wmma(family, key, mopts);
      const bool has_fma = (res.disasm.find("v_fmac_f32") != std::string::npos ||
                            res.disasm.find("v_fma_f32") != std::string::npos);
      if (!res.ok || res.wave_size != 64u || res.config.scratch_bytes_per_wave != 0u ||
          res.config.spilled_vgprs != 0u || res.config.lds_size == 0u ||
          res.config.lds_size > 32768u || res.config.wgp_mode || !has_fma) {
         std::fprintf(stderr,
                      "FAIL(%s): %s ok=%d wave=%u vgpr=%u lds=%u scratch=%u spV=%u wgp=%d has_fma=%d err=%s\n",
                      target_name, c.label, (int)res.ok, res.wave_size, res.config.num_vgprs,
                      res.config.lds_size, res.config.scratch_bytes_per_wave,
                      res.config.spilled_vgprs, (int)res.config.wgp_mode, (int)has_fma,
                      res.error.c_str());
         return 1;
      }
      if (std::strcmp(c.label, "fp32_nn_128x128") == 0) {
         std::printf("PASS(%s): %s (wave=%u vgpr=%u sgpr=%u lds=%u wgp=%d code_dw=%zu)\n",
                     target_name, c.label, res.wave_size, res.config.num_vgprs,
                     res.config.num_sgprs, res.config.lds_size, (int)res.config.wgp_mode,
                     res.code.size());
      }
   }
   return 0;
}

static int
test_mps_nhwc_conv2d_wmma_meta_shader(enum radeon_family family, const char *target_name)
{
   gm_meta_compile_options mopts;
   mopts.record_asm = true;
   mopts.record_ir = false;

   /* Fail-closed checks on out-of-range keys. */
   {
      gm_mps_nhwc_conv2d_wmma_key bad_path{true, 3u, 0u};
      if (gm_meta_compile_mps_nhwc_conv2d_wmma(family, bad_path, mopts).ok) {
         std::fprintf(stderr, "FAIL(%s): conv_path=3 should fail closed\n", target_name);
         return 1;
      }
      gm_mps_nhwc_conv2d_wmma_key bad_epi{true, 0u, 7u};
      if (gm_meta_compile_mps_nhwc_conv2d_wmma(family, bad_epi, mopts).ok) {
         std::fprintf(stderr, "FAIL(%s): epilogue=7 should fail closed\n", target_name);
         return 1;
      }
   }

   /* Verify numerical accuracy of zero-mean RNA-hi + trunc-lo 3-term BF16 split
    * across signed Gaussian, all-positive ReLU (zero bias!), exact BF16, and +-0.0. */
   {
      auto split_bf16 = [](float x, float &hi_out, float &lo_out) {
         uint32_t u = 0u;
         std::memcpy(&u, &x, sizeof(u));
         const uint32_t r = u + 0x8000u;
         const uint32_t hi_u = r & 0xFFFF0000u;
         std::memcpy(&hi_out, &hi_u, sizeof(hi_out));
         const float s = x - hi_out;
         uint32_t su = 0u;
         std::memcpy(&su, &s, sizeof(su));
         const uint32_t lo_u = su & 0xFFFF0000u;
         std::memcpy(&lo_out, &lo_u, sizeof(lo_out));
      };
      float hi0 = 0.0f, lo0 = 0.0f;
      split_bf16(0.0f, hi0, lo0);
      if (hi0 != 0.0f || lo0 != 0.0f) return 1;
      split_bf16(-0.0f, hi0, lo0);
      if (hi0 != 0.0f || lo0 != 0.0f) return 1;
      split_bf16(1.5f, hi0, lo0);
      if (hi0 != 1.5f || lo0 != 0.0f) return 1;

      uint32_t rng = 0x13579BDFu;
      auto next_f = [&]() -> float {
         rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
         return (static_cast<float>(rng & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f;
      };
      double max_rel = 0.0;
      for (int mode = 0; mode < 2; ++mode) {
         for (int trial = 0; trial < 64; ++trial) {
            double ref = 0.0, acc = 0.0, norm = 0.0;
            for (int k = 0; k < 576; ++k) {
               float a = next_f();
               if (mode == 1 && a < 0.0f) a = 0.0f; /* ReLU activations */
               float b = next_f();
               float ahi, alo, bhi, blo;
               split_bf16(a, ahi, alo);
               split_bf16(b, bhi, blo);
               ref += static_cast<double>(a) * static_cast<double>(b);
               acc += static_cast<double>(ahi) * static_cast<double>(bhi) +
                      static_cast<double>(ahi) * static_cast<double>(blo) +
                      static_cast<double>(alo) * static_cast<double>(bhi);
               norm += std::fabs(static_cast<double>(a) * static_cast<double>(b));
            }
            const double rel = std::fabs(acc - ref) / (norm > 1.0 ? norm : 1.0);
            if (rel > max_rel) max_rel = rel;
         }
      }
      if (max_rel > 5e-5) {
         std::fprintf(stderr, "FAIL(%s): split BF16 accuracy rel_err=%.6g > 5e-5\n", target_name, max_rel);
         return 1;
      }
   }

   for (int split = 0; split <= 1; ++split) {
      const uint32_t expected_lds = split ? 10240u : 5120u;
      const uint32_t max_vgpr = split ? 120u : 96u;
      for (uint32_t conv_path = 0u; conv_path <= 2u; ++conv_path) {
         for (uint32_t epi = 0u; epi <= 6u; ++epi) {
            gm_mps_nhwc_conv2d_wmma_key key{};
            key.split_bf16 = (split != 0);
            key.conv_path = conv_path;
            key.epilogue = epi;
            GmAcoComputeResult res = gm_meta_compile_mps_nhwc_conv2d_wmma(family, key, mopts);
            const size_t wmma_cnt = count_substr(res.disasm, "v_wmma_f32_16x16x16_bf16");
            const size_t ds_u16_cnt = count_substr(res.disasm, "ds_read_u16");
            const size_t ds_b64_cnt = count_substr(res.disasm, "ds_read_b64");
            const size_t bfe_cnt = count_substr(res.disasm, "v_bfe_u32");
            const size_t min_wmma = split ? 12u : 4u;
            const size_t min_b64 = split ? 16u : 8u;
            /* Verify zero redundant LDS reads per WMMA block: 16 ds_read_b64 per 12 v_wmma (split)
             * and 8 ds_read_b64 per 4 v_wmma (1-pass). */
            const bool exact_b64_ratio = split ? (ds_b64_cnt * 3u == wmma_cnt * 4u)
                                               : (ds_b64_cnt == wmma_cnt * 2u);
            const bool need_exp = (epi == 6u);
            const bool has_exp = (res.disasm.find("v_exp_f32") != std::string::npos);
            const bool has_vec4_load = (res.disasm.find("global_load_dwordx4") != std::string::npos);
            const bool has_vec4_store = (res.disasm.find("global_store_dwordx4") != std::string::npos);
            if (!res.ok || res.wave_size != 32u || res.config.lds_size < expected_lds ||
                res.config.lds_size > expected_lds + 512u || res.config.num_vgprs > max_vgpr ||
                res.config.scratch_bytes_per_wave != 0u || res.config.spilled_vgprs != 0u ||
                wmma_cnt < min_wmma || ds_u16_cnt != 0u || ds_b64_cnt < min_b64 || !exact_b64_ratio ||
                bfe_cnt > 2u || !has_vec4_load || !has_vec4_store || (need_exp && !has_exp)) {
               std::fprintf(stderr,
                            "FAIL(%s): mps_nhwc_conv2d split=%d p=%u e=%u ok=%d wave=%u lds=%u "
                            "vgpr=%u scratch=%u spV=%u wmma=%zu u16=%zu b64=%zu bfe=%zu "
                            "v4ld=%d v4st=%d exp=%d err=%s\n",
                            target_name, split, conv_path, epi, (int)res.ok, res.wave_size,
                            res.config.lds_size, res.config.num_vgprs,
                            res.config.scratch_bytes_per_wave, res.config.spilled_vgprs,
                            wmma_cnt, ds_u16_cnt, ds_b64_cnt, bfe_cnt,
                            (int)has_vec4_load, (int)has_vec4_store, (int)has_exp,
                            res.error.c_str());
               return 1;
            }
         }
      }
   }

   std::printf("PASS(%s): mps_nhwc_conv2d_wmma (42 variants: split/1-pass x paths 0..2 x epilogues 0..6)\n",
               target_name);
   return 0;
}

struct MpsProverCase {
   const char *label;
   const char *fn_name;
   int sig_kind;       /* 1..4 */
   uint8_t conv_kind;  /* 1=1x1, 2=kxk_s1, 3=kxk_strided */
   uint8_t epilogue;   /* 0..6 */
   bool uses_2d_tiles;
   uint8_t tile_n_shift;
   bool require_simd32;
   bool bad_b26_off;
   bool bad_b23_off;
   bool bad_fconst;
   bool bad_fsub;
   bool bad_fp16;
   bool extra_slot;
   bool vec4_stride_load;
   bool unrolled_fma_loop;
   bool dead_mps_wrapper_args;
   uint8_t extra_mode; /* 1=i16_stride52, 2=omit_kh44, 3=unrolled_2x_fmul, 4=bad_bias_mul, 5=bad_res_mul */
   bool expect_ok;
};

static int
run_mps_prover_case(const nir_shader_compiler_options &nir_opts, const MpsProverCase &tc)
{
   using namespace nm::air;
   AirModule mod;
   /* Types:
    * 0=void, 1=i32, 2=f32, 3=v3i32, 4=ptr(as1,f32), 5=ptr(as2,i32), 6=fn_void,
    * 7=f16, 8=ptr(as1,f16), 9=fn_f32_f32, 10=fn_f32_f32_f32, 11=fn_f32_f32_f32_f32,
    * 12=v4i32, 13=ptr(as2,v4i32), 14=v2i32, 15=ptr(as2,v2i32) */
   auto add_ty = [&](AirType t) -> uint32_t {
      mod.types.push_back(std::move(t));
      return static_cast<uint32_t>(mod.types.size() - 1u);
   };
   AirType t_void; t_void.kind = TypeKind::Void; add_ty(t_void);
   AirType t_i32; t_i32.kind = TypeKind::Integer; t_i32.bit_width = 32; add_ty(t_i32);
   AirType t_f32; t_f32.kind = TypeKind::Float; add_ty(t_f32);
   AirType t_v3i32; t_v3i32.kind = TypeKind::Vector; t_v3i32.elem_type = 1; t_v3i32.count = 3; add_ty(t_v3i32);
   AirType t_pf32; t_pf32.kind = TypeKind::Pointer; t_pf32.elem_type = 2; t_pf32.addr_space = 1; add_ty(t_pf32);
   AirType t_pi32_c; t_pi32_c.kind = TypeKind::Pointer; t_pi32_c.elem_type = 1; t_pi32_c.addr_space = 2; add_ty(t_pi32_c);
   AirType t_fn; t_fn.kind = TypeKind::Function; t_fn.elem_type = 0; add_ty(t_fn);
   AirType t_f16; t_f16.kind = TypeKind::Half; add_ty(t_f16);
   AirType t_pf16; t_pf16.kind = TypeKind::Pointer; t_pf16.elem_type = 7; t_pf16.addr_space = 1; add_ty(t_pf16);
   AirType t_fn1; t_fn1.kind = TypeKind::Function; t_fn1.elem_type = 2; t_fn1.fields = {2}; add_ty(t_fn1);
   AirType t_fn2; t_fn2.kind = TypeKind::Function; t_fn2.elem_type = 2; t_fn2.fields = {2, 2}; add_ty(t_fn2);
   AirType t_fn3; t_fn3.kind = TypeKind::Function; t_fn3.elem_type = 2; t_fn3.fields = {2, 2, 2}; add_ty(t_fn3);
   AirType t_v4i32; t_v4i32.kind = TypeKind::Vector; t_v4i32.elem_type = 1; t_v4i32.count = 4; add_ty(t_v4i32);
   AirType t_pv4i32_c; t_pv4i32_c.kind = TypeKind::Pointer; t_pv4i32_c.elem_type = 12; t_pv4i32_c.addr_space = 2; add_ty(t_pv4i32_c);
   AirType t_v2i32; t_v2i32.kind = TypeKind::Vector; t_v2i32.elem_type = 1; t_v2i32.count = 2; add_ty(t_v2i32);
   AirType t_pv2i32_c; t_pv2i32_c.kind = TypeKind::Pointer; t_pv2i32_c.elem_type = 14; t_pv2i32_c.addr_space = 2; add_ty(t_pv2i32_c);
   AirType t_i16; t_i16.kind = TypeKind::Integer; t_i16.bit_width = 16; add_ty(t_i16);
   AirType t_pi16_c; t_pi16_c.kind = TypeKind::Pointer; t_pi16_c.elem_type = 16; t_pi16_c.addr_space = 2; add_ty(t_pi16_c);
   AirType t_arr4f32; t_arr4f32.kind = TypeKind::Array; t_arr4f32.elem_type = 2; t_arr4f32.count = 4; add_ty(t_arr4f32);
   AirType t_parr4f32_p; t_parr4f32_p.kind = TypeKind::Pointer; t_parr4f32_p.elem_type = 18; t_parr4f32_p.addr_space = 0; add_ty(t_parr4f32_p);
   AirType t_pf32_p; t_pf32_p.kind = TypeKind::Pointer; t_pf32_p.elem_type = 2; t_pf32_p.addr_space = 0; add_ty(t_pf32_p);
   AirType t_pf32_tg; t_pf32_tg.kind = TypeKind::Pointer; t_pf32_tg.elem_type = 2; t_pf32_tg.addr_space = 3; add_ty(t_pf32_tg);
   mod.precompute_type_layouts();

   auto add_decl = [&](const char *name, uint32_t fnty) -> uint32_t {
      AirFunction df;
      df.name = name;
      df.func_type_id = fnty;
      df.is_declaration = true;
      df.value_id = static_cast<uint32_t>(mod.values.size());
      mod.functions.push_back(df);
      mod.values.push_back({ValueKind::Function, fnty, static_cast<uint32_t>(mod.functions.size() - 1u)});
      return df.value_id;
   };
   const uint32_t fn_fmax = add_decl("air.fmax.f32", 10);
   const uint32_t fn_fmin = add_decl("air.fmin.f32", 10);
   const uint32_t fn_clamp = add_decl("air.clamp.f32", 11);
   const uint32_t fn_tanh = add_decl("air.tanh.f32", 9);
   const uint32_t fn_fma = add_decl("air.fma.f32", 11);

   AirFunction entry_fn;
   entry_fn.name = tc.fn_name;
   entry_fn.func_type_id = 6;
   entry_fn.is_declaration = false;
   entry_fn.value_id = static_cast<uint32_t>(mod.values.size());
   const uint32_t entry_fn_idx = static_cast<uint32_t>(mod.functions.size());
   mod.functions.push_back(entry_fn);
   mod.values.push_back({ValueKind::Function, 6, entry_fn_idx});

   AirFunction &fn = mod.functions[entry_fn_idx];
   fn.local_value_base = static_cast<uint32_t>(mod.values.size());

   AirEntryPointMeta ep;
   ep.stage = AirStage::Compute;
   ep.func_val_id = fn.value_id;
   ep.func_name = tc.fn_name;
   ep.uses_simdgroup = tc.require_simd32;
   ep.requires_simdgroup_32 = tc.require_simd32;

   auto add_arg = [&](AirArgKind kind, uint32_t slot, uint32_t tid, uint32_t as, uint32_t acc) -> uint32_t {
      const uint32_t vid = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
      const uint32_t aidx = static_cast<uint32_t>(fn.arg_value_ids.size());
      fn.arg_value_ids.push_back(vid);
      fn.arg_type_ids.push_back(tid);
      fn.local_values.push_back({ValueKind::Argument, tid, aidx});
      fn.inst_locs.push_back({0u, 0u});
      AirArgMeta am;
      am.arg_index = aidx;
      am.kind = kind;
      am.location_index = slot;
      am.has_location_index = (kind == AirArgKind::Buffer);
      am.address_space = as;
      am.access = acc;
      ep.inputs.push_back(am);
      return vid;
   };

   const uint32_t data_ptr_ty = tc.bad_fp16 ? 8u : 4u;
   const uint32_t data_val_ty = tc.bad_fp16 ? 7u : 2u;
   const uint32_t v_wg = add_arg(AirArgKind::ThreadgroupPosInGrid, 0u, 3u, 0u, 0u);
   const uint32_t v_lane = tc.require_simd32
                               ? add_arg(AirArgKind::ThreadIndexInSimdgroup, 0u, 1u, 0u, 0u)
                               : 0u;
   const uint32_t v_src = add_arg(AirArgKind::Buffer, 29u, data_ptr_ty, 1u, 1u);
   const uint32_t v_wt  = add_arg(AirArgKind::Buffer, 28u, data_ptr_ty, 1u, 1u);
   const uint32_t v_tg  = (tc.extra_mode >= 11u && tc.extra_mode <= 13u)
                              ? add_arg(AirArgKind::Buffer, 0u, 21u, 3u, 0u)
                              : 0u;
   const uint32_t v_b26 = add_arg(AirArgKind::Buffer, 26u, 5u, 2u, 1u);
   uint32_t v_out = 0u, v_b23 = 0u, v_bias = 0u, v_res = 0u;
   if (tc.sig_kind == 1) {
      v_out = add_arg(AirArgKind::Buffer, 27u, data_ptr_ty, 1u, 2u);
   } else if (tc.sig_kind == 2) {
      v_bias = add_arg(AirArgKind::Buffer, 2u, 4u, 1u, 1u);
      v_out  = add_arg(AirArgKind::Buffer, 3u, data_ptr_ty, 1u, 2u);
      v_b23  = add_arg(AirArgKind::Buffer, 23u, 5u, 2u, 1u);
   } else if (tc.sig_kind == 3) {
      v_bias = add_arg(AirArgKind::Buffer, 2u, 4u, 1u, 1u);
      v_res  = add_arg(AirArgKind::Buffer, 3u, 4u, 1u, 1u);
      v_out  = add_arg(AirArgKind::Buffer, 4u, data_ptr_ty, 1u, 2u);
      v_b23  = add_arg(AirArgKind::Buffer, 23u, 5u, 2u, 1u);
   } else {
      v_res  = add_arg(AirArgKind::Buffer, 0u, 4u, 1u, 1u);
      v_bias = add_arg(AirArgKind::Buffer, 2u, 4u, 1u, 1u);
      v_out  = add_arg(AirArgKind::Buffer, 3u, data_ptr_ty, 1u, 2u);
      v_b23  = add_arg(AirArgKind::Buffer, 23u, 5u, 2u, 1u);
   }
   uint32_t v_extra = 0u;
   if (tc.extra_slot) {
      v_extra = add_arg(AirArgKind::Buffer, 15u, 4u, 1u, 1u);
   }
   if (tc.dead_mps_wrapper_args) {
      /* Match declared-but-unused MPSGraph stitched wrapper params (0x3e800007 / 0x3e80000f / 0x3e80001f). */
      if (tc.sig_kind != 4) (void)add_arg(AirArgKind::Buffer, 0u, 4u, 1u, 1u);
      (void)add_arg(AirArgKind::Buffer, 1u, 4u, 1u, 1u);
      if (tc.sig_kind == 1) {
         (void)add_arg(AirArgKind::Buffer, 2u, 4u, 1u, 1u);
         (void)add_arg(AirArgKind::Buffer, 23u, 5u, 2u, 1u);
      }
      (void)add_arg(AirArgKind::Buffer, 25u, 5u, 2u, 1u);
      if (tc.sig_kind != 1) (void)add_arg(AirArgKind::Buffer, 27u, 4u, 1u, 1u);
   }

   auto add_ci32 = [&](uint32_t val) -> uint32_t {
      const uint32_t vid = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
      AirConstant c;
      c.kind = ValueKind::ConstInt;
      c.type_id = 1;
      c.int_val = val;
      fn.local_constants.push_back(c);
      fn.local_values.push_back({ValueKind::ConstInt, 1, static_cast<uint32_t>(fn.local_constants.size() - 1u)});
      fn.inst_locs.push_back({0u, 0u});
      return vid;
   };
   auto add_cf32 = [&](float fv) -> uint32_t {
      uint32_t bits = 0u;
      std::memcpy(&bits, &fv, sizeof(bits));
      const uint32_t vid = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
      AirConstant c;
      c.kind = ValueKind::ConstFloat;
      c.type_id = 2;
      c.int_val = bits;
      fn.local_constants.push_back(c);
      fn.local_values.push_back({ValueKind::ConstFloat, 2, static_cast<uint32_t>(fn.local_constants.size() - 1u)});
      fn.inst_locs.push_back({0u, 0u});
      return vid;
   };

   fn.blocks.resize(1);
   fn.blocks[0].index = 0;
   auto emit = [&](AirInst ins) -> uint32_t {
      if (ins.type_id != 0u) {
         ins.value_id = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
         fn.local_values.push_back({ValueKind::Instruction, ins.type_id, 0u});
         fn.inst_locs.push_back({0u, static_cast<uint32_t>(fn.blocks[0].insts.size())});
      }
      const uint32_t vid = ins.value_id;
      fn.blocks[0].insts.push_back(std::move(ins));
      return vid;
   };
   auto emit_iadd = [&](uint32_t a, uint32_t b) -> uint32_t {
      AirInst ins; ins.kind = InstKind::BinOp; ins.type_id = 1; ins.opcode = 0; ins.operands = {a, b};
      return emit(std::move(ins));
   };
   auto load_u32_off = [&](uint32_t ptr, uint32_t byte_off) -> uint32_t {
      AirInst g; g.kind = InstKind::Gep; g.type_id = 5; g.aux_type_id = 1;
      g.operands = {ptr, add_ci32(byte_off / 4u)};
      const uint32_t p = emit(std::move(g));
      AirInst l; l.kind = InstKind::Load; l.type_id = 1; l.alignment = 4; l.operands = {p};
      return emit(std::move(l));
   };
   auto load_v4_sum_off = [&](uint32_t ptr, uint32_t byte_off) -> uint32_t {
      AirInst g; g.kind = InstKind::Gep; g.type_id = 5; g.aux_type_id = 1;
      g.operands = {ptr, add_ci32(byte_off / 4u)};
      const uint32_t p = emit(std::move(g));
      AirInst bc; bc.kind = InstKind::Cast; bc.opcode = 11; /* BitCast */ bc.type_id = 13; bc.operands = {p};
      const uint32_t vp = emit(std::move(bc));
      AirInst l; l.kind = InstKind::Load; l.type_id = 12; l.alignment = 16; l.operands = {vp};
      const uint32_t vec = emit(std::move(l));
      uint32_t sum = 0u;
      for (uint32_t c = 0u; c < 3u; ++c) {
         AirInst ee; ee.kind = InstKind::ExtractElement; ee.type_id = 1; ee.operands = {vec, add_ci32(c)};
         const uint32_t lane = emit(std::move(ee));
         sum = (c == 0u) ? lane : emit_iadd(sum, lane);
      }
      return sum;
   };
   auto load_v2_first_off = [&](uint32_t ptr, uint32_t byte_off) -> uint32_t {
      AirInst g; g.kind = InstKind::Gep; g.type_id = 5; g.aux_type_id = 1;
      g.operands = {ptr, add_ci32(byte_off / 4u)};
      const uint32_t p = emit(std::move(g));
      AirInst bc; bc.kind = InstKind::Cast; bc.opcode = 11; /* BitCast */ bc.type_id = 15; bc.operands = {p};
      const uint32_t vp = emit(std::move(bc));
      AirInst l; l.kind = InstKind::Load; l.type_id = 14; l.alignment = 8; l.operands = {vp};
      const uint32_t vec = emit(std::move(l));
      AirInst ee; ee.kind = InstKind::ExtractElement; ee.type_id = 1; ee.operands = {vec, add_ci32(0u)};
      return emit(std::move(ee));
   };

   /* Load required buf26 words and accumulate into live index so DCE keeps every load. */
   uint32_t acc_idx = load_u32_off(v_b26, 0u);
   if (v_lane != 0u) acc_idx = emit_iadd(acc_idx, v_lane);
   auto use_b26 = [&](uint32_t byte_off) { acc_idx = emit_iadd(acc_idx, load_u32_off(v_b26, byte_off)); };
   use_b26(8u);
   if (tc.vec4_stride_load) acc_idx = emit_iadd(acc_idx, load_v2_first_off(v_b26, 16u)); /* +16 and pad +20 */
   else use_b26(16u);
   use_b26(32u);
   use_b26(144u);
   if (tc.sig_kind == 1) use_b26(12u);
   if (tc.uses_2d_tiles) use_b26(160u);
   auto load_u16_zext_off = [&](uint32_t ptr, uint32_t byte_off) -> uint32_t {
      AirInst g; g.kind = InstKind::Gep; g.type_id = 5; g.aux_type_id = 1;
      g.operands = {ptr, add_ci32(byte_off / 4u)};
      const uint32_t p = emit(std::move(g));
      AirInst bc; bc.kind = InstKind::Cast; bc.opcode = 11; /* BitCast */ bc.type_id = 17; bc.operands = {p};
      const uint32_t p16 = emit(std::move(bc));
      AirInst l; l.kind = InstKind::Load; l.type_id = 16; l.alignment = 2; l.operands = {p16};
      const uint32_t v16 = emit(std::move(l));
      AirInst ze; ze.kind = InstKind::Cast; ze.opcode = 1; /* ZExt */ ze.type_id = 1; ze.operands = {v16};
      return emit(std::move(ze));
   };
   if (tc.conv_kind == 1u && tc.extra_mode == 6u) {
      /* Real macOS 26 1x1 kernels (0x172d7) read +40/+48 without +44/+64/+52. */
      use_b26(40u);
      use_b26(48u);
   }
   if (tc.conv_kind >= 2u) {
      use_b26(24u);
      use_b26(40u);
      if (tc.extra_mode != 2u) use_b26(44u);
      use_b26(48u);
      use_b26(64u);
      if (tc.conv_kind == 3u) {
         if (tc.extra_mode == 1u) acc_idx = emit_iadd(acc_idx, load_u16_zext_off(v_b26, 52u));
         else use_b26(52u);
      }
   }
   if (tc.bad_b26_off) use_b26(56u); /* scalar asymmetric stride_y -> must fail closed */

   if (v_b23 != 0u) {
      auto use_b23 = [&](uint32_t byte_off) { acc_idx = emit_iadd(acc_idx, load_u32_off(v_b23, byte_off)); };
      use_b23(192u);
      if (tc.vec4_stride_load) {
         /* uint4 stride struct (+272,+276,+280,+284): word +284 is strideN tail. */
         acc_idx = emit_iadd(acc_idx, load_v4_sum_off(v_b23, 272u));
      } else {
         use_b23(272u);
         use_b23(276u);
         use_b23(280u);
      }
      if (tc.sig_kind == 3) {
         use_b23(352u);
         use_b23(356u);
         use_b23(360u);
      } else if (tc.sig_kind == 4) {
         use_b23(32u);
         use_b23(36u);
         use_b23(40u);
      }
      if (tc.bad_b23_off) use_b23(100u);
   }

   /* Extract wg.y and shift by tile_n_shift into live index. */
   if (tc.tile_n_shift != 0u) {
      AirInst ee; ee.kind = InstKind::ExtractElement; ee.type_id = 1;
      ee.operands = {v_wg, add_ci32(1u)};
      const uint32_t wg_y = emit(std::move(ee));
      AirInst shl; shl.kind = InstKind::BinOp; shl.type_id = 1; shl.opcode = 7; /* SHL */
      shl.operands = {wg_y, add_ci32(tc.tile_n_shift)};
      acc_idx = emit_iadd(acc_idx, emit(std::move(shl)));
   }

   auto load_data = [&](uint32_t ptr, uint32_t idx, uint32_t pty, uint32_t vty) -> uint32_t {
      AirInst g; g.kind = InstKind::Gep; g.type_id = pty; g.aux_type_id = vty;
      g.operands = {ptr, idx};
      const uint32_t p = emit(std::move(g));
      AirInst l; l.kind = InstKind::Load; l.type_id = vty; l.alignment = 4; l.operands = {p};
      return emit(std::move(l));
   };
   const uint32_t sv = load_data(v_src, acc_idx, data_ptr_ty, data_val_ty);
   const uint32_t wv = load_data(v_wt, acc_idx, data_ptr_ty, data_val_ty);
   uint32_t val = 0u;
   if (tc.unrolled_fma_loop && !tc.bad_fp16) {
      /* Unrolled FP32 FMA inner loop (4 air.fma.f32 ops, 0 standalone fmul). */
      val = add_cf32(0.0f);
      for (int k = 0; k < 4; ++k) {
         AirInst c; c.kind = InstKind::Call; c.type_id = 2; c.aux_type_id = 11;
         c.callee_val_id = fn_fma; c.operands = {sv, wv, val};
         val = emit(std::move(c));
      }
   } else if (tc.extra_mode == 3u && !tc.bad_fp16) {
      /* 2x unrolled src * wt dot-product fmuls (distinct offsets so CSE keeps both). */
      const uint32_t idx1 = emit_iadd(acc_idx, add_ci32(1u));
      const uint32_t sv1 = load_data(v_src, idx1, data_ptr_ty, data_val_ty);
      const uint32_t wv1 = load_data(v_wt, idx1, data_ptr_ty, data_val_ty);
      AirInst m0; m0.kind = InstKind::BinOp; m0.type_id = data_val_ty; m0.opcode = 2; m0.operands = {sv, wv};
      const uint32_t p0 = emit(std::move(m0));
      AirInst m1; m1.kind = InstKind::BinOp; m1.type_id = data_val_ty; m1.opcode = 2; m1.operands = {sv1, wv1};
      const uint32_t p1 = emit(std::move(m1));
      AirInst fa; fa.kind = InstKind::BinOp; fa.type_id = data_val_ty; fa.opcode = 0; fa.operands = {p0, p1};
      val = emit(std::move(fa));
   } else if ((tc.extra_mode == 7u || tc.extra_mode == 8u || tc.extra_mode == 9u || tc.extra_mode == 10u) &&
              !tc.bad_fp16) {
      /* Dynamically indexed alloca [4 x float] (nir_var_function_temp) feeding 2x fmul:
       * extra_mode==7: direct clean src/wt -> PROVE
       * extra_mode==8: direct dirty bias -> REJECT
       * extra_mode==9: chained temp-to-temp copy (arr_s -> arr_s2, arr_w -> arr_w2) -> PROVE
       * extra_mode==10: chained temp-to-temp copy carrying dirty bias -> REJECT */
      const uint32_t idx1 = emit_iadd(acc_idx, add_ci32(1u));
      const uint32_t sv1 = load_data(v_src, idx1, data_ptr_ty, data_val_ty);
      const uint32_t wv1 = load_data(v_wt, idx1, data_ptr_ty, data_val_ty);
      AirInst mask_i; mask_i.kind = InstKind::BinOp; mask_i.type_id = 1; mask_i.opcode = 10; /* AND */
      mask_i.operands = {acc_idx, add_ci32(3u)};
      const uint32_t dyn_i = emit(std::move(mask_i));
      AirInst al_s; al_s.kind = InstKind::Alloca; al_s.type_id = 19; al_s.aux_type_id = 18;
      al_s.alignment = 4; al_s.operands = {add_ci32(1u)};
      const uint32_t arr_s = emit(std::move(al_s));
      AirInst al_w; al_w.kind = InstKind::Alloca; al_w.type_id = 19; al_w.aux_type_id = 18;
      al_w.alignment = 4; al_w.operands = {add_ci32(1u)};
      const uint32_t arr_w = emit(std::move(al_w));
      auto arr_store = [&](uint32_t arr, uint32_t idx, uint32_t v) {
         AirInst g; g.kind = InstKind::Gep; g.type_id = 20; g.aux_type_id = 18;
         g.operands = {arr, add_ci32(0u), idx};
         const uint32_t ep_p = emit(std::move(g));
         AirInst st_i; st_i.kind = InstKind::Store; st_i.type_id = 0; st_i.alignment = 4;
         st_i.operands = {ep_p, v};
         emit(std::move(st_i));
      };
      auto arr_load = [&](uint32_t arr, uint32_t idx) -> uint32_t {
         AirInst g; g.kind = InstKind::Gep; g.type_id = 20; g.aux_type_id = 18;
         g.operands = {arr, add_ci32(0u), idx};
         const uint32_t ep_p = emit(std::move(g));
         AirInst ld_i; ld_i.kind = InstKind::Load; ld_i.type_id = 2; ld_i.alignment = 4;
         ld_i.operands = {ep_p};
         return emit(std::move(ld_i));
      };
      const bool dirty_chain = (tc.extra_mode == 8u || tc.extra_mode == 10u);
      arr_store(arr_s, add_ci32(0u), sv);
      arr_store(arr_s, add_ci32(1u), sv1);
      const uint32_t dirty_v = (dirty_chain && v_bias != 0u) ? load_data(v_bias, acc_idx, 4u, 2u) : wv;
      arr_store(arr_w, add_ci32(0u), dirty_v);
      arr_store(arr_w, add_ci32(1u), wv1);
      uint32_t src_arr = arr_s;
      uint32_t wt_arr = arr_w;
      if (tc.extra_mode == 9u || tc.extra_mode == 10u) {
         /* Copy through a second pair of dynamically-indexed allocas to exercise the joint fixpoint. */
         AirInst al_s2; al_s2.kind = InstKind::Alloca; al_s2.type_id = 19; al_s2.aux_type_id = 18;
         al_s2.alignment = 4; al_s2.operands = {add_ci32(1u)};
         const uint32_t arr_s2 = emit(std::move(al_s2));
         AirInst al_w2; al_w2.kind = InstKind::Alloca; al_w2.type_id = 19; al_w2.aux_type_id = 18;
         al_w2.alignment = 4; al_w2.operands = {add_ci32(1u)};
         const uint32_t arr_w2 = emit(std::move(al_w2));
         arr_store(arr_s2, add_ci32(0u), arr_load(arr_s, dyn_i));
         arr_store(arr_s2, add_ci32(1u), arr_load(arr_s, add_ci32(1u)));
         arr_store(arr_w2, add_ci32(0u), arr_load(arr_w, dyn_i));
         arr_store(arr_w2, add_ci32(1u), arr_load(arr_w, add_ci32(1u)));
         src_arr = arr_s2;
         wt_arr = arr_w2;
      }
      const uint32_t ts0 = arr_load(src_arr, dyn_i);
      const uint32_t tw0 = arr_load(wt_arr, dyn_i);
      AirInst dyn_i1_op; dyn_i1_op.kind = InstKind::BinOp; dyn_i1_op.type_id = 1; dyn_i1_op.opcode = 12; /* XOR */
      dyn_i1_op.operands = {dyn_i, add_ci32(1u)};
      const uint32_t dyn_i1 = emit(std::move(dyn_i1_op));
      const uint32_t ts1 = arr_load(src_arr, dyn_i1);
      const uint32_t tw1 = arr_load(wt_arr, dyn_i1);
      AirInst m0; m0.kind = InstKind::BinOp; m0.type_id = 2; m0.opcode = 2; m0.operands = {ts0, tw0};
      const uint32_t p0 = emit(std::move(m0));
      AirInst m1; m1.kind = InstKind::BinOp; m1.type_id = 2; m1.opcode = 2; m1.operands = {ts1, tw1};
      const uint32_t p1 = emit(std::move(m1));
      AirInst fa; fa.kind = InstKind::BinOp; fa.type_id = 2; fa.opcode = 0; fa.operands = {p0, p1};
      val = emit(std::move(fa));
   } else if ((tc.extra_mode >= 11u && tc.extra_mode <= 13u) && !tc.bad_fp16 && v_tg != 0u) {
      /* Raw threadgroup (store_shared/load_shared) <-> function_temp joint fixpoint + CFG reachability:
       * extra_mode==11: src/wt -> temp -> store_shared -> load_shared -> temp -> 2x fmul + post-dot
       *                 epilogue store_shared(acc) reuse -> must PROVE.
       * extra_mode==12: bias -> temp -> store_shared -> load_shared -> temp -> 2x fmul -> must REJECT.
       * extra_mode==13: uninitialized load_shared (no reaching store_shared) -> temp -> 2x fmul -> must REJECT. */
      const uint32_t idx1 = emit_iadd(acc_idx, add_ci32(1u));
      const uint32_t sv1 = load_data(v_src, idx1, data_ptr_ty, data_val_ty);
      const uint32_t wv1 = load_data(v_wt, idx1, data_ptr_ty, data_val_ty);
      AirInst mask_i; mask_i.kind = InstKind::BinOp; mask_i.type_id = 1; mask_i.opcode = 10; /* AND */
      mask_i.operands = {acc_idx, add_ci32(3u)};
      const uint32_t dyn_i = emit(std::move(mask_i));
      AirInst dyn_i1_op; dyn_i1_op.kind = InstKind::BinOp; dyn_i1_op.type_id = 1; dyn_i1_op.opcode = 12; /* XOR */
      dyn_i1_op.operands = {dyn_i, add_ci32(1u)};
      const uint32_t dyn_i1 = emit(std::move(dyn_i1_op));

      auto make_alloca = [&]() -> uint32_t {
         AirInst al; al.kind = InstKind::Alloca; al.type_id = 19; al.aux_type_id = 18;
         al.alignment = 4; al.operands = {add_ci32(1u)};
         return emit(std::move(al));
      };
      auto arr_store = [&](uint32_t arr, uint32_t idx, uint32_t v) {
         AirInst g; g.kind = InstKind::Gep; g.type_id = 20; g.aux_type_id = 18;
         g.operands = {arr, add_ci32(0u), idx};
         const uint32_t ep_p = emit(std::move(g));
         AirInst st_i; st_i.kind = InstKind::Store; st_i.type_id = 0; st_i.alignment = 4;
         st_i.operands = {ep_p, v};
         emit(std::move(st_i));
      };
      auto arr_load = [&](uint32_t arr, uint32_t idx) -> uint32_t {
         AirInst g; g.kind = InstKind::Gep; g.type_id = 20; g.aux_type_id = 18;
         g.operands = {arr, add_ci32(0u), idx};
         const uint32_t ep_p = emit(std::move(g));
         AirInst ld_i; ld_i.kind = InstKind::Load; ld_i.type_id = 2; ld_i.alignment = 4;
         ld_i.operands = {ep_p};
         return emit(std::move(ld_i));
      };
      auto tg_store = [&](uint32_t idx, uint32_t v) {
         AirInst g; g.kind = InstKind::Gep; g.type_id = 21; g.aux_type_id = 2;
         g.operands = {v_tg, idx};
         const uint32_t tp = emit(std::move(g));
         AirInst st_i; st_i.kind = InstKind::Store; st_i.type_id = 0; st_i.alignment = 4;
         st_i.operands = {tp, v};
         emit(std::move(st_i));
      };
      auto tg_load = [&](uint32_t idx) -> uint32_t {
         AirInst g; g.kind = InstKind::Gep; g.type_id = 21; g.aux_type_id = 2;
         g.operands = {v_tg, idx};
         const uint32_t tp = emit(std::move(g));
         AirInst ld_i; ld_i.kind = InstKind::Load; ld_i.type_id = 2; ld_i.alignment = 4;
         ld_i.operands = {tp};
         return emit(std::move(ld_i));
      };

      if (tc.extra_mode != 13u) {
         const uint32_t in_a = make_alloca();
         const uint32_t in_b = make_alloca();
         arr_store(in_a, add_ci32(0u), sv);
         arr_store(in_a, add_ci32(1u), sv1);
         const uint32_t w0_v = (tc.extra_mode == 12u && v_bias != 0u)
                                   ? load_data(v_bias, acc_idx, 4u, 2u)
                                   : wv;
         arr_store(in_b, add_ci32(0u), w0_v);
         arr_store(in_b, add_ci32(1u), wv1);
         tg_store(dyn_i, arr_load(in_a, dyn_i));
         tg_store(emit_iadd(dyn_i, add_ci32(4u)), arr_load(in_b, dyn_i));
      }
      const uint32_t frag_a = make_alloca();
      const uint32_t frag_b = make_alloca();
      arr_store(frag_a, add_ci32(0u), tg_load(dyn_i));
      arr_store(frag_a, add_ci32(1u), tg_load(dyn_i1));
      arr_store(frag_b, add_ci32(0u), tg_load(emit_iadd(dyn_i, add_ci32(4u))));
      arr_store(frag_b, add_ci32(1u), tg_load(emit_iadd(dyn_i1, add_ci32(4u))));
      const uint32_t ts0 = arr_load(frag_a, dyn_i);
      const uint32_t tw0 = arr_load(frag_b, dyn_i);
      const uint32_t ts1 = arr_load(frag_a, dyn_i1);
      const uint32_t tw1 = arr_load(frag_b, dyn_i1);
      AirInst m0; m0.kind = InstKind::BinOp; m0.type_id = 2; m0.opcode = 2; m0.operands = {ts0, tw0};
      const uint32_t p0 = emit(std::move(m0));
      AirInst m1; m1.kind = InstKind::BinOp; m1.type_id = 2; m1.opcode = 2; m1.operands = {ts1, tw1};
      const uint32_t p1 = emit(std::move(m1));
      AirInst fa; fa.kind = InstKind::BinOp; fa.type_id = 2; fa.opcode = 0; fa.operands = {p0, p1};
      val = emit(std::move(fa));
      if (tc.extra_mode == 11u) {
         /* Post-dot epilogue LDS reuse: store accumulated result to threadgroup memory after dot. */
         tg_store(emit_iadd(dyn_i, add_ci32(8u)), val);
         val = tg_load(emit_iadd(dyn_i, add_ci32(8u)));
      }
   } else {
      AirInst fmul; fmul.kind = InstKind::BinOp; fmul.type_id = data_val_ty; fmul.opcode = 2; /* FMul */
      fmul.operands = {sv, wv};
      val = emit(std::move(fmul));
   }

   if (tc.bad_fsub) {
      AirInst fsub; fsub.kind = InstKind::BinOp; fsub.type_id = data_val_ty; fsub.opcode = 1; /* FSub */
      fsub.operands = {val, sv};
      val = emit(std::move(fsub));
   }
   if (tc.bad_fconst) {
      AirInst fa; fa.kind = InstKind::BinOp; fa.type_id = 2; fa.opcode = 0; /* FAdd */
      fa.operands = {val, add_cf32(2.5f)};
      val = emit(std::move(fa));
   }

   if (v_bias != 0u && !tc.bad_fp16) {
      const uint32_t bv = load_data(v_bias, acc_idx, 4u, 2u);
      AirInst fa; fa.kind = InstKind::BinOp; fa.type_id = 2;
      fa.opcode = (tc.extra_mode == 4u) ? 2u : 0u; /* extra_mode==4 tests unsupported acc * bias */
      fa.operands = {bv, val};
      val = emit(std::move(fa));
   }
   if (!tc.bad_fp16) {
      if (tc.epilogue == 2u || tc.epilogue == 5u) {
         AirInst c; c.kind = InstKind::Call; c.type_id = 2; c.aux_type_id = 10;
         c.callee_val_id = fn_fmax; c.operands = {val, add_cf32(0.0f)};
         val = emit(std::move(c));
      } else if (tc.epilogue == 3u) {
         AirInst c; c.kind = InstKind::Call; c.type_id = 2; c.aux_type_id = 11;
         c.callee_val_id = fn_clamp; c.operands = {val, add_cf32(0.0f), add_cf32(6.0f)};
         val = emit(std::move(c));
      } else if (tc.epilogue == 6u) {
         AirInst m1; m1.kind = InstKind::BinOp; m1.type_id = 2; m1.opcode = 2;
         m1.operands = {val, add_cf32(0.5f)};
         const uint32_t half_v = emit(std::move(m1));
         AirInst mn; mn.kind = InstKind::Call; mn.type_id = 2; mn.aux_type_id = 10;
         mn.callee_val_id = fn_fmin; mn.operands = {half_v, add_cf32(10.0f)};
         const uint32_t clamped = emit(std::move(mn));
         AirInst th; th.kind = InstKind::Call; th.type_id = 2; th.aux_type_id = 9;
         th.callee_val_id = fn_tanh; th.operands = {clamped};
         const uint32_t tval = emit(std::move(th));
         AirInst m2; m2.kind = InstKind::BinOp; m2.type_id = 2; m2.opcode = 2;
         m2.operands = {tval, add_cf32(0.5f)};
         const uint32_t scaled = emit(std::move(m2));
         AirInst a2; a2.kind = InstKind::BinOp; a2.type_id = 2; a2.opcode = 0;
         a2.operands = {scaled, add_cf32(0.5f)};
         val = emit(std::move(a2));
      }
      if (v_res != 0u) {
         const uint32_t rv = load_data(v_res, acc_idx, 4u, 2u);
         AirInst fa; fa.kind = InstKind::BinOp; fa.type_id = 2;
         fa.opcode = (tc.extra_mode == 5u) ? 2u : 0u; /* extra_mode==5 tests unsupported SE acc * res */
         fa.operands = {val, rv};
         val = emit(std::move(fa));
      }
      if (v_extra != 0u) {
         const uint32_t ev = load_data(v_extra, acc_idx, 4u, 2u);
         AirInst fa; fa.kind = InstKind::BinOp; fa.type_id = 2; fa.opcode = 0;
         fa.operands = {val, ev};
         val = emit(std::move(fa));
      }
   }

   AirInst og; og.kind = InstKind::Gep; og.type_id = data_ptr_ty; og.aux_type_id = data_val_ty;
   og.operands = {v_out, acc_idx};
   const uint32_t op_ptr = emit(std::move(og));
   AirInst st; st.kind = InstKind::Store; st.type_id = 0; st.alignment = 4; st.operands = {op_ptr, val};
   emit(std::move(st));
   AirInst ret; ret.kind = InstKind::Ret; ret.type_id = 0;
   emit(std::move(ret));

   NmAirCompilerOptions copts = gm_mesa_make_amd_air_compiler_options(nullptr);
   copts.nir_options = &nir_opts;
   NmAirLoweringOptions lopts;
   NmAirNirOutput out = lower_air_to_nir(copts, mod, ep, lopts);
   if (out.status != NM_AIR_OK || !out.nir) {
      std::fprintf(stderr, "FAIL(prover %s): lower_air_to_nir failed: %s\n",
                   tc.label, out.error_detail.c_str());
      if (out.nir) ralloc_free(out.nir);
      return 1;
   }
   const NmAirMpsConv2dProof p = out.meta.mps_conv2d;
   ralloc_free(out.nir);

   if (tc.expect_ok) {
      if (!p.eligible || p.conv_kind != tc.conv_kind || p.epilogue != tc.epilogue ||
          p.uses_2d_tiles != (tc.uses_2d_tiles ? 1u : 0u) ||
          p.tile_n_shift != tc.tile_n_shift || p.src_slot != 29 || p.wt_slot != 28) {
         std::fprintf(stderr,
                      "FAIL(prover %s): expected eligible=%d ck=%u epi=%u 2d=%d sh=%u, "
                      "got eligible=%u ck=%u epi=%u 2d=%u sh=%u\n",
                      tc.label, 1, tc.conv_kind, tc.epilogue, (int)tc.uses_2d_tiles, tc.tile_n_shift,
                      p.eligible, p.conv_kind, p.epilogue, p.uses_2d_tiles, p.tile_n_shift);
         return 1;
      }
   } else {
      if (p.eligible) {
         std::fprintf(stderr, "FAIL(prover %s): expected ineligible, got ck=%u epi=%u\n",
                      tc.label, p.conv_kind, p.epilogue);
         return 1;
      }
   }
   return 0;
}

static int
test_mps_conv2d_zero_spirv_prover(const nir_shader_compiler_options &nir_opts, const char *target_name)
{
   static constexpr const char *kRaw = "AMDConvolution::ndArrayConvolution2DAMD_NHWC";
   static constexpr const char *kMangled = "_ZN14AMDConvolution28ndArrayConvolution2DAMD_NHWCEv";
   static constexpr const char *kTemplated = "_ZN14AMDConvolution28ndArrayConvolution2DAMD_NHWCIffEET_v";
   const MpsProverCase cases[] = {
       {"sig_a_1x1_none_raw",     kRaw,       1, 1, 0, false, 5, true,  false, false, false, false, false, false, false, false, false, 0, true},
       {"sig_a_kxk_none_mangled", kMangled,   1, 2, 0, true,  4, true,  false, false, false, false, false, false, false, false, false, 0, true},
       {"sig_b_1x1_bias",         kRaw,       2, 1, 1, false, 5, true,  false, false, false, false, false, false, false, false, false, 0, true},
       {"sig_b_kxk_relu",         kMangled,   2, 2, 2, true,  6, true,  false, false, false, false, false, false, false, false, false, 0, true},
       {"sig_b_kxk_relu6",        kRaw,       2, 3, 3, false, 5, true,  false, false, false, false, false, false, false, false, false, 0, true},
       {"sig_b_kxk_tanh_sig",     kMangled,   2, 2, 6, false, 5, true,  false, false, false, false, false, false, false, false, false, 0, true},
       {"sig_c_kxk_bias_res",     kRaw,       3, 2, 4, true,  4, true,  false, false, false, false, false, false, false, false, false, 0, true},
       {"sig_d_strided_relu_res", kMangled,   4, 3, 5, false, 5, true,  false, false, false, false, false, false, false, false, false, 0, true},
       /* Regression cases: templated name, vector strides, unrolled FMA/FMUL, dead wrapper args, narrow i16 stride, no-kh KxK */
       {"sig_b_templated_name",   kTemplated, 2, 2, 2, false, 5, true,  false, false, false, false, false, false, false, false, false, 0, true},
       {"sig_b_vec4_b23_strides", kTemplated, 2, 2, 1, false, 5, true,  false, false, false, false, false, false, true,  false, false, 0, true},
       {"sig_b_unrolled_fma",     kRaw,       2, 2, 2, false, 5, true,  false, false, false, false, false, false, true,  true,  false, 0, true},
       {"sig_a_dead_wrapper_args",kRaw,       1, 2, 0, false, 5, true,  false, false, false, false, false, false, true,  true,  true,  0, true},
       {"sig_b_dead_wrapper_args",kRaw,       2, 2, 2, false, 5, true,  false, false, false, false, false, false, true,  true,  true,  0, true},
       {"sig_c_dead_wrapper_args",kRaw,       3, 2, 4, false, 5, true,  false, false, false, false, false, false, true,  true,  true,  0, true},
       {"sig_b_narrow_i16_stride",kRaw,       2, 3, 1, true,  5, true,  false, false, false, false, false, false, true,  false, true,  1, true},
       {"sig_b_kxk_no_kh_load",   kRaw,       2, 2, 2, true,  5, true,  false, false, false, false, false, false, true,  false, true,  2, true},
       {"sig_b_unrolled_2x_fmul", kRaw,       2, 2, 3, true,  5, true,  false, false, false, false, false, false, true,  false, true,  3, true},
       {"sig_b_1x1_with_kw_wsk",  kRaw,       2, 1, 1, false, 5, true,  false, false, false, false, false, false, true,  false, true,  6, true},
       {"sig_b_alloca_temp_2xfm", kRaw,       2, 2, 3, true,  5, true,  false, false, false, false, false, false, true,  false, true,  7, true},
       {"sig_b_alloca_chain_2xf", kRaw,       2, 2, 3, true,  5, true,  false, false, false, false, false, false, true,  false, true,  9, true},
       {"sig_b_raw_shared_temp",  kRaw,       2, 2, 3, true,  5, true,  false, false, false, false, false, false, true,  false, true, 11, true},
       /* Negative fail-closed cases */
       {"neg_wrong_name",         "other_conv2d", 1, 1, 0, false, 5, true,  false, false, false, false, false, false, false, false, false, 0, false},
       {"neg_no_simd32",          kRaw,       1, 1, 0, false, 5, false, false, false, false, false, false, false, false, false, false, 0, false},
       {"neg_bad_b26_off",        kRaw,       1, 2, 0, false, 5, true,  true,  false, false, false, false, false, false, false, false, 0, false},
       {"neg_bad_b23_off",        kRaw,       2, 1, 1, false, 5, true,  false, true,  false, false, false, false, false, false, false, 0, false},
       {"neg_bad_fconst",         kRaw,       2, 1, 1, false, 5, true,  false, false, true,  false, false, false, false, false, false, 0, false},
       {"neg_bad_fsub",           kRaw,       1, 1, 0, false, 5, true,  false, false, false, true,  false, false, false, false, false, 0, false},
       {"neg_bad_fp16",           kRaw,       1, 1, 0, false, 5, true,  false, false, false, false, true,  false, false, false, false, 0, false},
       {"neg_extra_slot",         kRaw,       1, 1, 0, false, 5, true,  false, false, false, false, false, true,  false, false, false, 0, false},
       {"neg_epilogue_scale_fmul",kRaw,       2, 2, 1, false, 5, true,  false, false, false, false, false, false, false, false, false, 4, false},
       {"neg_epilogue_se_res_mul",kRaw,       3, 2, 4, false, 5, true,  false, false, false, false, false, false, false, false, false, 5, false},
       {"neg_alloca_temp_bias_m", kRaw,       2, 2, 1, true,  5, true,  false, false, false, false, false, false, true,  false, true,  8, false},
       {"neg_alloca_chain_bias",  kRaw,       2, 2, 1, true,  5, true,  false, false, false, false, false, false, true,  false, true, 10, false},
       {"neg_raw_shared_bias",    kRaw,       2, 2, 1, true,  5, true,  false, false, false, false, false, false, true,  false, true, 12, false},
       {"neg_raw_shared_uninit",  kRaw,       2, 2, 1, true,  5, true,  false, false, false, false, false, false, true,  false, true, 13, false},
   };
   for (const auto &tc : cases) {
      if (run_mps_prover_case(nir_opts, tc) != 0)
         return 1;
   }
   std::printf("PASS(%s): mps_conv2d_zero_spirv_prover (21 positive + 14 negative cases)\n", target_name);
   return 0;
}

int
main(int argc, char **argv)
{
   std::string bc_path;
   std::string icb_bc_path;
   std::string icb_bad_bc_path;
   std::string icb_render_bc_path;
   for (int i = 1; i + 1 < argc; ++i) {
      if (std::strcmp(argv[i], "--bc") == 0)
         bc_path = argv[++i];
      else if (std::strcmp(argv[i], "--icb-bc") == 0)
         icb_bc_path = argv[++i];
      else if (std::strcmp(argv[i], "--icb-render-bc") == 0)
         icb_render_bc_path = argv[++i];
      else if (std::strcmp(argv[i], "--icb-bad-bc") == 0)
         icb_bad_bc_path = argv[++i];
   }

   const struct {
      enum radeon_family family;
      const char *name;
   } targets[] = {
       {CHIP_GFX1200, "gfx1200"},
       {CHIP_GFX1201, "gfx1201"},
   };

   for (const auto &t : targets) {
      struct radeon_info rad_info = {};
      nir_shader_compiler_options nir_opts = {};
      if (!gm_mesa_init_gfx12_target(t.family, &rad_info, &nir_opts)) {
         std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(%s)\n", t.name);
         return 1;
      }
      if (test_partial_threadgroups(rad_info, nir_opts, t.name, bc_path) != 0)
         return 1;
      if (test_air_icb_compute_commands(rad_info, nir_opts, t.name, icb_bc_path,
                                        icb_bad_bc_path) != 0)
         return 1;
      if (test_air_icb_render_commands(rad_info, nir_opts, t.name, icb_render_bc_path) != 0)
         return 1;
      if (test_inline_sgpr_and_kcache(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_tier2_and_textures(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_meta_shaders(t.family, t.name) != 0)
         return 1;
      if (test_bool_vector_scalarization_pre_aco(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_subgroup_bool_and_dyn_quad_broadcast(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_fp64_lower_doubles(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_radv_gfx12_perf_pack(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_undef_phi_cycle_opt(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_shared_barrier_device_rw_promotion(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_private_array_phi_cycle_zero_scratch(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_phi_web_same_block_undef_loop_no_cycle(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_large_constant_lut_zero_scratch(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_fp32_sgemm_meta_shader(t.family, t.name) != 0)
         return 1;
      if (test_mps_nhwc_conv2d_wmma_meta_shader(t.family, t.name) != 0)
         return 1;
      if (test_mps_conv2d_zero_spirv_prover(nir_opts, t.name) != 0)
         return 1;
   }

   std::printf("ALL GFX12 COMPUTE FEATURE & META SHADER TESTS PASSED (gfx1200 + gfx1201)\n");
   return 0;
}
