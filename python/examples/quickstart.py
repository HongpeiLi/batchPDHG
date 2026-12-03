# Copyright 2026 Hongpei Li
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Solve 64 LPs that share a constraint matrix and an objective but differ in their right-hand sides."""

import numpy as np
import scipy.sparse as sp

import batch_pdhg as bp

rng = np.random.default_rng(0)
m, n, K = 200, 300, 64
A = sp.random(m, n, density=0.05, random_state=0, format="csr") + sp.eye(m, n, format="csr")
c = rng.uniform(-1.0, 1.0, n)  # 1-D: the same for every instance
b = (A @ rng.uniform(0.0, 1.0, (n, K))).T - 0.5  # (K, m): one per instance

# min c^T x  s.t.  b_k <= A x <= b_k + 1,  0 <= x <= 1
result = bp.solve(A, c, 0.0, 1.0, b, b + 1.0, eps_optimal_relative=1e-6, eps_feasible_relative=1e-6)

print("status     :", result.status.count("OPTIMAL"), "of", K, "optimal")
print("objectives :", np.round(result.primal_objective[:4], 6), "...")
print("iterations :", result.iterations.min(), "to", result.iterations.max())
print("solutions  :", result.x.shape, "primal,", result.y.shape, "dual")
