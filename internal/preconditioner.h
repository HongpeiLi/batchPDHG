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

// Modified from cuPDLPx internal/preconditioner.h.

#pragma once

#include "internal_types.h"

#ifdef __cplusplus
extern "C"
{
#endif

    rescale_info_t *batch_rescale_problem(const batch_pdhg_parameters_t *params, batch_pdhg_solver_state_t *state);

    void batch_rescale_info_free(rescale_info_t *info);

#ifdef __cplusplus
}
#endif
