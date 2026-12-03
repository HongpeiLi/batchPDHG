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

"""A Solver keeps the batch on the GPU: solve, change the data, and go on from the current iterates.
How many iterations a warm start saves depends on how far the new solutions are from the old ones.
"""

import numpy as np
import scipy.sparse as sp

import batch_pdhg as bp

rng = np.random.default_rng(0)
m, n, K = 200, 300, 64
A = sp.random(m, n, density=0.05, random_state=0, format="csr") + sp.eye(m, n, format="csr")
c = rng.uniform(-1.0, 1.0, n)
b = (A @ rng.uniform(0.0, 1.0, (n, K))).T - 0.5


def report(name, solver):
    r = solver.result()
    print("%-34s %2d/%d optimal, %6.0f iterations on average" % (name, sum(r.optimal), K, r.iterations.mean()))


with bp.Solver(A, c, 0.0, 1.0, b, b + 1.0, eps_optimal_relative=1e-6, eps_feasible_relative=1e-6) as solver:
    solver.optimize()
    report("first solve", solver)

    # new right-hand sides: the matrix, its scaling and the iterates stay
    solver.update_constraint_bounds(b + 0.05, b + 1.05)
    solver.optimize()
    report("new constraint bounds", solver)

    # a different objective per instance, and wider variable bounds
    solver.update_objective(c + 0.05 * rng.standard_normal((K, n)))
    solver.update_variable_bounds(-0.1, 1.1)
    solver.optimize()
    report("new objective and variable bounds", solver)

    # the same iterates, a tighter tolerance
    solver.optimize(eps_optimal_relative=1e-8, eps_feasible_relative=1e-8)
    report("same iterates, tolerance 1e-8", solver)

    # your own loop: start somewhere, run in chunks, look at the iterates between them
    x, y = solver.solution()
    solver.set_start(x + 0.01, y)
    while solver.iterate(1000, check_termination=True) > 0:
        gap = solver.residuals()["relative_objective_gap"]
        print("  after %5d iterations: largest relative gap %.1e" % (solver.total_count, gap.max()))
    report("from a perturbed start", solver)
