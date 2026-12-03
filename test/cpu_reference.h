/*
Copyright 2026 Hongpei Li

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

// Sequential CPU version of the batched solver (the preconditioning and the iteration of cuPDLPx),
// to check the GPU code.

#pragma once

#include "batch_pdhg.h"
#include "lp_generator.h"

typedef struct cpu_reference cpu_reference_t;

// step_size is the one of the GPU state; the power iteration is not repeated here.
cpu_reference_t *cpu_reference_create(const test_lp_t *lp, const batch_pdhg_parameters_t *params, double step_size);

void cpu_reference_run(cpu_reference_t *ref, int num_iterations);

// restarts the instances with mask[b] != 0, all of them if mask is NULL
void cpu_reference_restart(cpu_reference_t *ref, const unsigned char *mask);

// PDHG point in the original space, instance-major
void cpu_reference_solution(const cpu_reference_t *ref, double *primal, double *dual);

void cpu_reference_free(cpu_reference_t *ref);
