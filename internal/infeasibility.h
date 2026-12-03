/*
Copyright 2026 Hongpei Li

Derived from cuPDLPx (https://github.com/MIT-Lu-Lab/cuPDLPx),
Copyright 2025 Haihao Lu, licensed under the Apache License, Version 2.0.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Modified from cuPDLPx internal/infeasibility.h.

#pragma once

#include "utils.h"

#ifdef __cplusplus
extern "C"
{
#endif

    // Same two halves as termination.h; the host half adds |A||d| and |A^T||y| only when a candidate
    // passes its objective margin.

    // Owns every buffer of a check, so that a check never allocates.
    batch_infeas_ctx_t *batch_infeasibility_context_create(batch_pdhg_solver_state_t *state);

    void batch_infeasibility_context_destroy(batch_infeas_ctx_t *ctx);

    void batch_compute_infeasibility_device(batch_pdhg_solver_state_t *state);

    // Keeps the best ray of each side per instance.
    void batch_compute_infeasibility_host(batch_pdhg_solver_state_t *state, double objective_margin);

    // All three: the device half, the copy of the candidate scalars, the host half.
    void batch_compute_infeasibility(batch_pdhg_solver_state_t *state, double objective_margin);

#ifdef __cplusplus
}
#endif
