/*
 * S4X-RPQ v1.1 Blackwell (sm_121 / NVIDIA DGX Spark GB10) Tuned Fused MoE Header
 * License: Apache-2.0
 */
#ifndef S4X_FUSED_MOE_V1P1_SM121_H
#define S4X_FUSED_MOE_V1P1_SM121_H

#include "s4x_fused_moe_v1p1_sm86.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef s4x_v1p1_sm86_fused_moe_desc_t s4x_v1p1_sm121_fused_moe_desc_t;

#define s4x_v1p1_sm121_fused_moe_workspace_bytes s4x_v1p1_sm86_fused_moe_workspace_bytes
#define s4x_v1p1_sm121_fused_moe                 s4x_v1p1_sm86_fused_moe
#define s4x_v1p1_sm121_fused_moe_f16             s4x_v1p1_sm86_fused_moe_f16

#ifdef __cplusplus
}
#endif

#endif /* S4X_FUSED_MOE_V1P1_SM121_H */
