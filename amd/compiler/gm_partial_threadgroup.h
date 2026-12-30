/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Garnet Contributors.
 *
 * gm_partial_threadgroup.h - threadgroup size of ragged dispatches, shared by the
 * AIR front end and the ACO bridge so that both report the same size.
 */
#ifndef GM_PARTIAL_THREADGROUP_H
#define GM_PARTIAL_THREADGROUP_H

#include <cstdint>
#include <cstdlib>
#include <cstring>

/*
 * Whether a partition-oblivious kernel keeps this threadgroup size for ragged dispatches.
 * Sizes that leave a wave half empty are packed into [256,1,1] grid tiles instead.
 */
inline bool gm_partial_tg_keeps_shape(const uint16_t wg[3])
{
   const char *env = std::getenv("GARNET_PARTIAL_TG_1D_TILES");
   if (env && std::strcmp(env, "1") == 0)
      return false;
   const uint64_t total = uint64_t{wg[0]} * wg[1] * wg[2];
   return total >= 32u && (wg[1] > 1 || wg[2] > 1 || total % 64u == 0u);
}

#endif
