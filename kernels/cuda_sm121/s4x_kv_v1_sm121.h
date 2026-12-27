/*
 * S4X-KV v1 Blackwell (sm_121 / NVIDIA DGX Spark GB10) Tuned Header
 * License: Apache-2.0
 */
#ifndef S4X_KV_V1_SM121_H
#define S4X_KV_V1_SM121_H

#include "s4x_kv_v1_sm86.h"

#ifdef __cplusplus
extern "C" {
#endif

#define s4x_kv_v1_sm121_seal_page64            s4x_kv_v1_sm86_seal_page64
#define s4x_kv_v1_sm121_seal_page64_refit      s4x_kv_v1_sm86_seal_page64_refit
#define s4x_kv_v1_sm121_decode_num_splits      s4x_kv_v1_sm86_decode_num_splits
#define s4x_kv_v1_sm121_decode_workspace_bytes s4x_kv_v1_sm86_decode_workspace_bytes
#define s4x_kv_v1_sm121_paged_decode           s4x_kv_v1_sm86_paged_decode

#ifdef __cplusplus
}
#endif

#endif /* S4X_KV_V1_SM121_H */
