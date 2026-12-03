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

"""Tests of the Python interface against HiGHS (scipy.optimize.linprog); they need a CUDA GPU."""

import math

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import linprog

import batch_pdhg as bp

pytestmark = pytest.mark.skipif(bp.device_count() == 0, reason="needs a CUDA GPU")

TIGHT = dict(eps_optimal_relative=1e-8, eps_feasible_relative=1e-8, iteration_limit=200000)


def random_batch(m=40, n=60, batch_size=4, seed=0, per_instance=False):
    """Feasible LPs with box bounds: (A, values or None, c, lv, uv, lc, uc), data per instance."""
    rng = np.random.default_rng(seed)
    A = sp.random(m, n, density=0.15, random_state=seed, format="csr") + sp.eye(m, n, format="csr")
    A = sp.csr_matrix(A)
    A.sum_duplicates()
    A.sort_indices()
    values = A.data * 10.0 ** rng.uniform(-0.5, 0.5, (batch_size, A.nnz)) if per_instance else None
    x0 = rng.uniform(0.0, 1.0, (batch_size, n))
    Ax = np.stack([instance_matrix(A, values, k) @ x0[k] for k in range(batch_size)])
    lc = Ax - rng.uniform(0.0, 1.0, (batch_size, m))
    uc = np.where(rng.uniform(size=(batch_size, m)) < 0.5, Ax + rng.uniform(0.0, 1.0, (batch_size, m)), np.inf)
    c = rng.uniform(-1.0, 1.0, (batch_size, n))
    lv, uv = np.zeros(n), np.full(n, 2.0)
    return A, values, c, lv, uv, lc, uc


def instance_matrix(A, values, k):
    return A if values is None else sp.csr_matrix((values[k], A.indices, A.indptr), shape=A.shape)


def highs_values(A, values, c, lv, uv, lc, uc):
    """The optimal value of every instance by HiGHS."""
    batch_size, n = c.shape
    out = np.empty(batch_size)
    for k in range(batch_size):
        Ak = instance_matrix(A, values, k)
        lo, up = np.broadcast_to(lc, (batch_size, A.shape[0]))[k], np.broadcast_to(uc, (batch_size, A.shape[0]))[k]
        has_lo, has_up = np.isfinite(lo), np.isfinite(up)
        r = linprog(
            c[k],
            A_ub=sp.vstack([Ak[has_up], -Ak[has_lo]]),
            b_ub=np.concatenate([up[has_up], -lo[has_lo]]),
            bounds=np.column_stack([np.broadcast_to(lv, (batch_size, n))[k], np.broadcast_to(uv, (batch_size, n))[k]]),
            method="highs",
        )
        assert r.status == 0, r.message
        out[k] = r.fun
    return out


def assert_values(result, expected, tolerance=1e-5):
    assert all(result.optimal), result.status
    error = np.abs(result.primal_objective - expected) / (1.0 + np.abs(expected))
    assert error.max() < tolerance, error


@pytest.mark.parametrize("per_instance", [False, True])
def test_solve_matches_highs(per_instance):
    A, values, c, lv, uv, lc, uc = random_batch(per_instance=per_instance)
    result = bp.solve(A, c, lv, uv, lc, uc, matrix_values=values, **TIGHT)
    assert result.x.shape == (4, 60) and result.y.shape == (4, 40)
    assert_values(result, highs_values(A, values, c, lv, uv, lc, uc))


def test_dense_matrix_and_common_vectors():
    A, _, c, lv, uv, lc, uc = random_batch(batch_size=3)
    # one objective for all instances, given once; the matrix as a dense array
    common = bp.solve(A.toarray(), c[0], lv, uv, lc, uc)
    copies = bp.solve(A, np.repeat(c[:1], 3, axis=0), lv, uv, lc, uc)
    assert np.array_equal(common.x, copies.x) and np.array_equal(common.y, copies.y)


def test_continue_with_tighter_tolerance():
    A, values, c, lv, uv, lc, uc = random_batch(seed=1)
    with bp.Solver(A, c, lv, uv, lc, uc) as solver:
        solver.optimize(eps_optimal_relative=1e-4, eps_feasible_relative=1e-4)
        loose = solver.result()
        solver.optimize(**TIGHT)
        tight = solver.result()
    assert all(loose.optimal) and all(tight.optimal)
    assert tight.relative_primal_residual.max() < 1e-8 and tight.relative_dual_residual.max() < 1e-8
    assert_values(tight, highs_values(A, values, c, lv, uv, lc, uc))


def test_iterate_in_chunks_equals_optimize():
    A, _, c, lv, uv, lc, uc = random_batch(seed=2)
    with bp.Solver(A, c, lv, uv, lc, uc, **TIGHT) as a, bp.Solver(A, c, lv, uv, lc, uc, **TIGHT) as b:
        a.optimize()
        b.begin_solve()
        calls = 0
        while b.iterate(1000, check_termination=True) > 0:
            calls += 1
        assert calls > 1
        assert a.termination_reasons() == b.termination_reasons()
        assert np.array_equal(a.iteration_counts(), b.iteration_counts())
        assert np.array_equal(a.solution()[0], b.solution()[0])


def test_update_constraint_bounds_warm_start():
    A, values, c, lv, uv, lc, uc = random_batch(seed=3)
    with bp.Solver(A, c, lv, uv, lc, uc, **TIGHT) as solver:
        solver.optimize()
        lc2, uc2 = lc - 0.05, uc + 0.05
        solver.update_constraint_bounds(lc2, uc2)
        solver.optimize()
        result = solver.result()
    assert_values(result, highs_values(A, values, c, lv, uv, lc2, uc2))


def test_update_objective_and_variable_bounds():
    A, values, c, lv, uv, lc, uc = random_batch(seed=4, per_instance=True)
    rng = np.random.default_rng(4)
    c2 = c + 0.1 * rng.standard_normal(c.shape)
    lv2, uv2 = np.full(lv.shape, -0.5), np.full(uv.shape, 3.0)
    with bp.Solver(A, c, lv, uv, lc, uc, matrix_values=values, **TIGHT) as solver:
        solver.optimize()
        solver.update_objective(c2)
        solver.update_variable_bounds(lv2, uv2)
        solver.optimize()
        result = solver.result()
    assert_values(result, highs_values(A, values, c2, lv2, uv2, lc, uc))


def test_set_start():
    A, _, c, lv, uv, lc, uc = random_batch(seed=5)
    solved = bp.solve(A, c, lv, uv, lc, uc, **TIGHT)
    with bp.Solver(A, c, lv, uv, lc, uc) as solver:
        solver.set_start(solved.x, solved.y)
        x, y = solver.solution()
        assert np.allclose(x, solved.x, rtol=1e-13, atol=1e-13) and np.allclose(y, solved.y, rtol=1e-13, atol=1e-13)
        solver.optimize()
        result = solver.result()
    # the first check (termination_evaluation_frequency iterations) stops every instance
    assert all(result.optimal) and result.iterations.max() <= 200
    with bp.Solver(A, c, lv, uv, lc, uc) as solver:
        solver.set_start(primal=solved.x[0])  # the same point for every instance, the dual side unchanged
        assert np.allclose(solver.solution()[0], solved.x[0], rtol=1e-13, atol=1e-13)


def test_custom_loop():
    A, _, c, lv, uv, lc, uc = random_batch(seed=6)
    with bp.Solver(A, c, lv, uv, lc, uc) as solver:
        solver.run_pdhg_iterations(100)
        solver.restart(np.arange(solver.batch_size) % 2 == 0)
        solver.set_primal_weights(2.0)
        assert np.all(solver.primal_weights() == 2.0)
        solver.reset_primal_weight()
        assert np.all(solver.primal_weights() == 1.0)  # bound-objective rescaling starts at 1
        solver.run_pdhg_iterations(500)
        assert solver.total_count == 600 and all(s == "UNSPECIFIED" for s in solver.termination_reasons())
        assert np.all(np.isfinite(solver.residuals()["relative_primal_residual"]))
        assert solver.step_sizes().shape == (solver.batch_size,) and solver.step_size > 0


def test_infeasible_instance():
    A, _, c, lv, uv, lc, uc = random_batch(seed=7)
    lc, uc = lc.copy(), uc.copy()
    lc[1, 0], uc[1, 0] = 1e6, math.inf  # x <= 2 cannot reach row 0 >= 1e6
    result = bp.solve(A, c, lv, uv, lc, uc, infeasibility_detection=bp.INFEASIBILITY_DETECTION_ON)
    assert result.status[1] == "PRIMAL_INFEASIBLE"
    assert all(s == "OPTIMAL" for k, s in enumerate(result.status) if k != 1)


def test_errors():
    A, _, c, lv, uv, lc, uc = random_batch(batch_size=2)
    with pytest.raises(ValueError):
        bp.Solver(A, c[:, :-1], lv, uv, lc, uc)
    bad = c.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        bp.Solver(A, bad, lv, uv, lc, uc)
    with pytest.raises(ValueError):
        bp.Solver(A, c, lv, uv, lc, uc, termination_evaluation_frequency=1)
    with pytest.raises(AttributeError):
        bp.Parameters(no_such_parameter=1)
    with pytest.raises(RuntimeError):
        bp.Solver(A, c, lv, uv, lc, uc, device=bp.device_count())
    with bp.Solver(A, c, lv, uv, lc, uc) as solver:
        with pytest.raises(ValueError):
            solver.update_constraint_bounds(lc[:, :-1], uc)
        with pytest.raises(ValueError):
            solver.update_objective(np.full_like(c, np.inf))
        with pytest.raises(ValueError):
            solver.set_start(dual=np.full(A.shape[0] + 1, 0.0))


def test_parameters():
    p = bp.Parameters(eps_optimal_relative=1e-6, verbose=False)
    q = p.copy(eps_optimal_relative=1e-3)
    assert p.eps_optimal_relative == 1e-6 and q.eps_optimal_relative == 1e-3
    assert "iteration_limit" in bp.Parameters.names() and "k_p" in bp.Parameters.names()
    assert "eps_optimal_relative=1e-06" in repr(p)
