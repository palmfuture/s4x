/*
 * S4X-KV v1 DSA Blackwell (sm_121 / NVIDIA DGX Spark GB10) Tuned Header
 * License: Apache-2.0
 */
#ifndef S4X_KV_V1_DSA_SM121_H
#define S4X_KV_V1_DSA_SM121_H

#include "s4x_kv_v1_dsa_sm86.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef s4x_kv_v1_sm86_dsa_desc_t s4x_kv_v1_sm121_dsa_desc_t;

#define s4x_kv_v1_sm121_dsa_num_splits      s4x_kv_v1_sm86_dsa_num_splits
#define s4x_kv_v1_sm121_dsa_workspace_bytes s4x_kv_v1_sm86_dsa_workspace_bytes
#define s4x_kv_v1_sm121_dsa_build_masks     s4x_kv_v1_sm86_dsa_build_masks
#define s4x_kv_v1_sm121_dsa_sparse_decode   s4x_kv_v1_sm86_dsa_sparse_decode

#ifdef __cplusplus
}
#endif

#endif /* S4X_KV_V1_DSA_SM121_H */
