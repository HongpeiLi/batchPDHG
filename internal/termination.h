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

// Modified from cuPDLPx internal/termination.h.

#pragma once

#include "utils.h"

#ifdef __cplusplus
extern "C"
{
#endif

    // A check runs in two halves so that it synchronizes once: a _device half only queues
    // kernels (and can be captured in a CUDA graph), a _host half only does arithmetic on
    // state->scalars_h, and the caller calls batch_fetch_device_scalars in between. The
    // functions without a suffix run all three.

    // Copies the scalars of all instances to the host and waits.
    void batch_fetch_device_scalars(batch_pdhg_solver_state_t *state);

    // Residuals and objective values of the PDHG points.
    void batch_compute_residual_device(batch_pdhg_solver_state_t *state);
    void batch_compute_residual_host(batch_pdhg_solver_state_t *state, batch_norm_type_t optimality_norm);

    // Fixed point error of the last major iteration.
    void batch_compute_fixed_point_error_device(batch_pdhg_solver_state_t *state);
    void batch_compute_fixed_point_error_host(batch_pdhg_solver_state_t *state);
    void batch_compute_fixed_point_error(batch_pdhg_solver_state_t *state);

    // Distances of the PDHG points to the restart anchors, the input of the PID update.
    void batch_launch_restart_reductions(batch_pdhg_solver_state_t *state);

    // Stops the active instances that meet the criteria or reach a limit.
    void batch_check_termination_criteria(batch_pdhg_solver_state_t *state,
                                          const batch_termination_criteria_t *criteria);

#ifdef __cplusplus
}
#endif
