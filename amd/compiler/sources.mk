# SPDX-License-Identifier: BSD-2-Clause-Patent
# Canonical NativeMetal-AMD GFX12 compiler source lists.
# Set COMPILER_DIR before including (defaults to the directory containing this file).

COMPILER_DIR ?= $(patsubst %/,%,$(dir $(lastword $(MAKEFILE_LIST))))
AIR_COMPILER_DIR ?= $(COMPILER_DIR)/../../air/compiler

include $(AIR_COMPILER_DIR)/sources.mk

ACO_BRIDGE_SRCS := \
	$(COMPILER_DIR)/aco_bridge/gm_mesa_aco_target_partial.cpp \
	$(COMPILER_DIR)/aco_bridge/gm_mesa_aco_descriptors.cpp \
	$(COMPILER_DIR)/aco_bridge/gm_mesa_aco_compile.cpp \
	$(COMPILER_DIR)/aco_bridge/gm_mesa_aco_fsr3.cpp \
	$(COMPILER_DIR)/aco_bridge/gm_mesa_aco_rt.cpp

GFX_BRIDGE_SRCS := \
	$(COMPILER_DIR)/gfx_bridge/gm_mesa_gfx_abi_io.cpp \
	$(COMPILER_DIR)/gfx_bridge/gm_mesa_gfx_ordered.cpp \
	$(COMPILER_DIR)/gfx_bridge/gm_mesa_gfx_lower.cpp \
	$(COMPILER_DIR)/gfx_bridge/gm_mesa_gfx_mesh_tess.cpp \
	$(COMPILER_DIR)/gfx_bridge/gm_mesa_gfx_parts.cpp

META_COMPUTE_SRCS := \
	$(COMPILER_DIR)/meta_compute/gm_nir_meta_blit.cpp \
	$(COMPILER_DIR)/meta_compute/gm_nir_meta_mtl4.cpp \
	$(COMPILER_DIR)/meta_compute/gm_nir_meta_ai_fx.cpp \
	$(COMPILER_DIR)/meta_compute/gm_nir_meta_icb.cpp

META_GFX_SRCS := \
	$(COMPILER_DIR)/gm_nir_meta_gfx.cpp
