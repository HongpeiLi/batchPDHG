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

"""The PDHG of cuPDLPx for a batch of LPs  min c_k^T x  s.t.  lc_k <= A_k x <= uc_k,  lv_k <= x <= uv_k
with one sparsity pattern, on one GPU. A vector is 1-D (common to the instances) or (batch_size, length).
"""

import ctypes
import os
import weakref
from ctypes import POINTER, Structure, byref, c_bool, c_char_p, c_double, c_int, c_size_t, c_ubyte, c_void_p
from dataclasses import dataclass

import numpy as np

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("batch-pdhg")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "Parameters",
    "Result",
    "Solver",
    "solve",
    "pattern_values",
    "device_count",
    "TERMINATION_REASONS",
    "INFEASIBILITY_DETECTION_OFF",
    "INFEASIBILITY_DETECTION_ON",
    "INFEASIBILITY_DETECTION_FINAL",
    "NORM_L2",
    "NORM_L_INF",
    "SPMM_FUSED",
    "SPMM_CUSPARSE",
    "SV_POWER_ITERATION",
    "SV_POCK_CHAMBOLLE_BOUND",
]

TERMINATION_REASONS = [
    "UNSPECIFIED",
    "OPTIMAL",
    "PRIMAL_INFEASIBLE",
    "DUAL_INFEASIBLE",
    "INFEASIBLE_OR_UNBOUNDED",
    "TIME_LIMIT",
    "ITERATION_LIMIT",
]
INFEASIBILITY_DETECTION_OFF, INFEASIBILITY_DETECTION_ON, INFEASIBILITY_DETECTION_FINAL = 0, 1, 2
NORM_L2, NORM_L_INF = 0, 1
SPMM_FUSED, SPMM_CUSPARSE = 0, 1
SV_POWER_ITERATION, SV_POCK_CHAMBOLLE_BOUND = 0, 1

_P_DOUBLE = POINTER(c_double)
_P_INT = POINTER(c_int)


class _RestartParameters(Structure):
    _fields_ = [
        ("artificial_restart_threshold", c_double),
        ("sufficient_reduction_for_restart", c_double),
        ("necessary_reduction_for_restart", c_double),
        ("k_p", c_double),
        ("k_i", c_double),
        ("k_d", c_double),
        ("i_smooth", c_double),
    ]


class _TerminationCriteria(Structure):
    _fields_ = [
        ("eps_optimal_relative", c_double),
        ("eps_feasible_relative", c_double),
        ("eps_infeasible_relative", c_double),
        ("infeasible_ray_objective_margin", c_double),
        ("time_sec_limit", c_double),
        ("iteration_limit", c_int),
    ]


class _PdhgParameters(Structure):
    _fields_ = [
        ("l_inf_ruiz_iterations", c_int),
        ("has_pock_chambolle_alpha", c_bool),
        ("pock_chambolle_alpha", c_double),
        ("bound_objective_rescaling", c_bool),
        ("verbose", c_bool),
        ("termination_evaluation_frequency", c_int),
        ("sv_max_iter", c_int),
        ("sv_tol", c_double),
        ("termination_criteria", _TerminationCriteria),
        ("restart_params", _RestartParameters),
        ("reflection_coefficient", c_double),
        ("optimality_norm", c_int),
        ("infeasibility_detection", c_int),
        ("geometric_mean_iterations", c_int),
        ("device", c_int),
        ("spmm_backend", c_int),
        ("cusparse_spmm_algorithm", c_int),
        ("use_cuda_graph", c_bool),
        ("max_singular_value", c_double),
        ("sv_estimate", c_int),
    ]


class _LpProblem(Structure):
    _fields_ = [
        ("num_variables", c_int),
        ("num_constraints", c_int),
        ("batch_size", c_int),
        ("variable_lower_bound", _P_DOUBLE),
        ("variable_upper_bound", _P_DOUBLE),
        ("objective_vector", _P_DOUBLE),
        ("constraint_matrix_row_pointers", _P_INT),
        ("constraint_matrix_col_indices", _P_INT),
        ("constraint_matrix_values", _P_DOUBLE),
        ("constraint_matrix_num_nonzeros", c_int),
        ("constraint_matrix_per_instance", c_bool),
        ("constraint_lower_bound", _P_DOUBLE),
        ("constraint_upper_bound", _P_DOUBLE),
        ("objective_vector_shared", c_bool),
        ("variable_bounds_shared", c_bool),
        ("constraint_bounds_shared", c_bool),
        ("primal_start", _P_DOUBLE),
        ("dual_start", _P_DOUBLE),
    ]


class _Residual(Structure):
    _fields_ = [
        ("absolute_primal_residual", c_double),
        ("relative_primal_residual", c_double),
        ("absolute_dual_residual", c_double),
        ("relative_dual_residual", c_double),
        ("primal_objective_value", c_double),
        ("dual_objective_value", c_double),
        ("objective_gap", c_double),
        ("relative_objective_gap", c_double),
    ]


_STATE = c_void_p
_SIGNATURES = {
    "batch_set_default_parameters": (None, [POINTER(_PdhgParameters)]),
    "batch_validate_parameters": (c_int, [POINTER(_PdhgParameters), c_char_p, c_size_t]),
    "batch_validate_problem": (c_int, [POINTER(_LpProblem), c_char_p, c_size_t]),
    "batch_get_device_count": (c_int, []),
    "batch_initialize_solver_state": (_STATE, [POINTER(_LpProblem), POINTER(_PdhgParameters)]),
    "batch_optimize": (None, [_STATE, POINTER(_PdhgParameters)]),
    "batch_begin_solve": (None, [_STATE]),
    "batch_iterate": (c_int, [_STATE, POINTER(_PdhgParameters), c_int, c_bool]),
    "batch_update_constraint_bounds": (c_int, [_STATE, _P_DOUBLE, _P_DOUBLE, c_bool]),
    "batch_update_variable_bounds": (c_int, [_STATE, _P_DOUBLE, _P_DOUBLE, c_bool]),
    "batch_update_objective_vector": (c_int, [_STATE, _P_DOUBLE, c_bool]),
    "batch_set_start": (c_int, [_STATE, _P_DOUBLE, _P_DOUBLE]),
    "batch_run_pdhg_iterations": (None, [_STATE, c_int]),
    "batch_perform_restart": (None, [_STATE, POINTER(c_ubyte)]),
    "batch_set_primal_weight": (None, [_STATE, _P_DOUBLE]),
    "batch_reset_primal_weight": (None, [_STATE]),
    "batch_get_primal_weight": (None, [_STATE, _P_DOUBLE]),
    "batch_compute_residual": (None, [_STATE, POINTER(_Residual)]),
    "batch_get_solution": (None, [_STATE, _P_DOUBLE, _P_DOUBLE]),
    "batch_get_termination_reason": (None, [_STATE, _P_INT]),
    "batch_get_iteration_count": (None, [_STATE, _P_INT]),
    "batch_get_total_count": (c_int, [_STATE]),
    "batch_get_step_size": (c_double, [_STATE]),
    "batch_get_max_singular_value": (c_double, [_STATE]),
    "batch_get_step_sizes": (None, [_STATE, _P_DOUBLE]),
    "batch_get_max_singular_values": (None, [_STATE, _P_DOUBLE]),
    "batch_pdhg_solver_state_free": (None, [_STATE]),
}


def _library_path():
    """BATCH_PDHG_LIB, the library of the installed package, or that of a CMake build of the source tree."""
    path = os.environ.get("BATCH_PDHG_LIB")
    if path:
        return path
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "libbatch_pdhg.so"), os.path.join(here, "..", "..", "build", "libbatch_pdhg.so")):
        if os.path.exists(path):
            return path
    raise OSError("libbatch_pdhg.so not found: install the package, build it with CMake, or set BATCH_PDHG_LIB")


def _apply(lib, signatures):
    for name, (restype, argtypes) in signatures.items():
        # a library without a function still loads; calling the function then fails
        if hasattr(lib, name):
            function = getattr(lib, name)
            function.restype = restype
            function.argtypes = argtypes


class _Library:
    """libbatch_pdhg, loaded at the first call into it."""

    _cdll = None

    def __getattr__(self, name):
        if _Library._cdll is None:
            lib = ctypes.CDLL(_library_path())
            _apply(lib, _SIGNATURES)
            _Library._cdll = lib
        return getattr(_Library._cdll, name)


_lib = _Library()


def _declare(signatures):
    """Types of more library functions, for modules built on this one."""
    _SIGNATURES.update(signatures)
    if _Library._cdll is not None:
        _apply(_Library._cdll, signatures)


def device_count():
    """The number of CUDA devices; 0 without a usable driver."""
    return _lib.batch_get_device_count()


def _doubles(array):
    """A C-contiguous float64 copy (or view) and its pointer; None gives NULL."""
    if array is None:
        return None, None
    a = np.ascontiguousarray(array, dtype=np.float64)
    return a, a.ctypes.data_as(_P_DOUBLE)


def _csr(matrix, pattern=False):
    """(indptr, indices, data, shape) of a matrix (dense, scipy.sparse, or such a tuple); with pattern it
    must be canonical CSR.
    """
    if isinstance(matrix, tuple):
        indptr, indices, data, shape = matrix
    else:
        import scipy.sparse as sp

        csr = matrix.tocsr() if sp.issparse(matrix) else sp.csr_matrix(np.asarray(matrix, dtype=np.float64))
        if pattern and not csr.has_canonical_format:
            raise ValueError("with matrix_values the matrix must be canonical CSR (sorted indices, no duplicates); "
                             "build it and the values with pattern_values")
        csr.sum_duplicates()
        indptr, indices, data, shape = csr.indptr, csr.indices, csr.data, csr.shape
    return (
        np.ascontiguousarray(indptr, dtype=np.int32),
        np.ascontiguousarray(indices, dtype=np.int32),
        np.ascontiguousarray(data, dtype=np.float64),
        (int(shape[0]), int(shape[1])),
    )


def pattern_values(pattern, matrices):
    """Per-instance values (len(matrices), nnz) of the matrices on the canonical CSR pattern of pattern,
    for Solver(matrix_values=...).
    """
    pattern = _canonical_csr(pattern)
    values = np.zeros((len(matrices), pattern.nnz))
    for k, matrix in enumerate(matrices):
        coo = matrix.tocoo()
        if coo.shape != pattern.shape:
            raise ValueError("matrix %d has shape %s, the pattern %s" % (k, coo.shape, pattern.shape))
        try:
            positions = _pattern_positions(pattern, coo.row, coo.col)
        except ValueError:
            raise ValueError("matrix %d has entries outside the pattern" % k) from None
        np.add.at(values[k], positions, coo.data)
    return values


def _pattern_positions(pattern, rows, cols):
    """The positions of the entries (rows, cols) among the nonzeros of a canonical CSR pattern."""
    m, n = pattern.shape
    keys = np.repeat(np.arange(m, dtype=np.int64), np.diff(pattern.indptr)) * n + pattern.indices
    wanted = np.asarray(rows, dtype=np.int64) * n + np.asarray(cols, dtype=np.int64)
    positions = np.searchsorted(keys, wanted)
    if np.any(positions >= len(keys)) or np.any(keys[np.minimum(positions, len(keys) - 1)] != wanted):
        raise ValueError("entries outside the pattern")
    return positions


def _canonical_csr(matrix):
    """A canonical scipy CSR copy (sorted indices, duplicates summed)."""
    import scipy.sparse as sp

    csr = sp.csr_matrix(matrix, dtype=np.float64, copy=True)
    csr.sum_duplicates()
    csr.sort_indices()
    return csr


def _batch_vectors(arrays, length, batch_size, names, finite=False):
    """Per-instance vectors with one shared flag: all 1-D or all (batch_size, length); a number is a vector
    of it, None stays None.
    """
    present = [a for a in arrays if a is not None]
    shared = all(np.ndim(a) <= 1 for a in present)
    out = []
    for a, name in zip(arrays, names):
        if a is None:
            out.append(None)
            continue
        a = np.asarray(a, dtype=np.float64)
        if a.ndim == 0:
            a = np.full(length, float(a))
        if shared:
            if a.shape != (length,):
                raise ValueError("%s must have length %d, got shape %s" % (name, length, a.shape))
        else:
            if a.ndim == 1:
                a = np.broadcast_to(a, (batch_size, length))
            if a.shape != (batch_size, length):
                raise ValueError("%s must have shape (%d, %d), got %s" % (name, batch_size, length, a.shape))
        if np.isnan(a).any() or (finite and not np.isfinite(a).all()):
            raise ValueError("%s must be %s" % (name, "finite" if finite else "free of NaN"))
        out.append(np.ascontiguousarray(a))
    return out, shared


class Parameters:
    """batch_pdhg_parameters_t with its defaults, e.g. Parameters(eps_optimal_relative=1e-6, verbose=True)."""

    def __init__(self, **values):
        object.__setattr__(self, "_c", _PdhgParameters())
        _lib.batch_set_default_parameters(byref(self._c))
        self.update(**values)

    @staticmethod
    def names():
        """The parameter names, including those of the termination criteria and the restarts."""
        nested = ("termination_criteria", "restart_params")
        names = [f[0] for f in _PdhgParameters._fields_ if f[0] not in nested]
        return names + [f[0] for f in _TerminationCriteria._fields_] + [f[0] for f in _RestartParameters._fields_]

    def _owner(self, name):
        for owner in (self._c.termination_criteria, self._c.restart_params, self._c):
            if any(field[0] == name for field in owner._fields_) and name not in ("termination_criteria",
                                                                                  "restart_params"):
                return owner
        raise AttributeError("no parameter %r" % name)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._owner(name), name)

    def __setattr__(self, name, value):
        setattr(self._owner(name), name, value)

    def update(self, **values):
        for name, value in values.items():
            setattr(self, name, value)
        return self

    def copy(self, **values):
        """A copy with some values changed."""
        other = Parameters()
        object.__setattr__(other, "_c", _PdhgParameters.from_buffer_copy(self._c))
        return other.update(**values)

    def validate(self):
        """Raise ValueError if a value is out of range."""
        message = ctypes.create_string_buffer(256)
        if _lib.batch_validate_parameters(byref(self._c), message, 256) != 0:
            raise ValueError(message.value.decode())

    def __repr__(self):
        return "Parameters(%s)" % ", ".join("%s=%r" % (name, getattr(self, name)) for name in self.names())


@dataclass
class Result:
    """The solution and the statistics of every instance of a batch."""

    x: np.ndarray  # (batch_size, num_variables)
    y: np.ndarray  # (batch_size, num_constraints)
    status: list  # names in TERMINATION_REASONS
    iterations: np.ndarray
    primal_objective: np.ndarray
    dual_objective: np.ndarray
    relative_primal_residual: np.ndarray
    relative_dual_residual: np.ndarray
    relative_gap: np.ndarray

    @property
    def optimal(self):
        return np.array([s == "OPTIMAL" for s in self.status])


class Solver:
    """A batch of LPs that stays on the GPU between solves: optimize, change data or the start, and go on
    from the current iterates. A_k = A, or per-instance values matrix_values (batch_size, nnz) on the
    canonical CSR pattern of A; None means c = 0 or no bound. Keyword arguments set Parameters.
    """

    def __init__(
        self,
        A,
        objective=None,
        variable_lower=None,
        variable_upper=None,
        constraint_lower=None,
        constraint_upper=None,
        batch_size=None,
        params=None,
        matrix_values=None,
        **parameters,
    ):
        self._state = None
        indptr, indices, data, (m, n) = _csr(A, pattern=matrix_values is not None)
        given = [objective, variable_lower, variable_upper, constraint_lower, constraint_upper, matrix_values]
        sizes = {np.shape(a)[0] for a in given if a is not None and np.ndim(a) == 2}
        if batch_size is None:
            if len(sizes) > 1:
                raise ValueError("2-D arrays disagree on batch_size: %s" % sorted(sizes))
            batch_size = sizes.pop() if sizes else 1
        K = int(batch_size)
        (c,), c_shared = _batch_vectors([objective], n, K, ["objective"], finite=True)
        (lv, uv), v_shared = _batch_vectors([variable_lower, variable_upper], n, K,
                                            ["variable_lower", "variable_upper"])
        (lc, uc), r_shared = _batch_vectors([constraint_lower, constraint_upper], m, K,
                                            ["constraint_lower", "constraint_upper"])
        if params is None:
            params = Parameters(**parameters)
        elif parameters:
            params = params.copy(**parameters)
        params.validate()
        self.params = params
        # the arrays stay referenced until the setup has copied them to the GPU
        (c, c_p), (lv, lv_p), (uv, uv_p) = _doubles(c), _doubles(lv), _doubles(uv)
        (lc, lc_p), (uc, uc_p) = _doubles(lc), _doubles(uc)
        per_instance = matrix_values is not None
        if per_instance:
            data = np.ascontiguousarray(matrix_values, dtype=np.float64)
            if data.shape != (K, int(indptr[-1])):
                raise ValueError("matrix_values must have shape (batch_size, nnz) = (%d, %d), got %s"
                                 % (K, int(indptr[-1]), data.shape))
        problem = _LpProblem(
            num_variables=n,
            num_constraints=m,
            batch_size=K,
            variable_lower_bound=lv_p,
            variable_upper_bound=uv_p,
            objective_vector=c_p,
            constraint_matrix_row_pointers=indptr.ctypes.data_as(_P_INT),
            constraint_matrix_col_indices=indices.ctypes.data_as(_P_INT),
            constraint_matrix_values=data.ctypes.data_as(_P_DOUBLE),
            constraint_matrix_num_nonzeros=int(indptr[-1]),
            constraint_matrix_per_instance=per_instance,
            constraint_lower_bound=lc_p,
            constraint_upper_bound=uc_p,
            objective_vector_shared=c_shared,
            variable_bounds_shared=v_shared,
            constraint_bounds_shared=r_shared,
        )
        message = ctypes.create_string_buffer(256)
        if _lib.batch_validate_problem(byref(problem), message, 256) != 0:
            raise ValueError(message.value.decode())
        devices = device_count()
        if self.params.device >= devices:
            raise RuntimeError("no CUDA device %d (%d found)" % (self.params.device, devices))
        state = _lib.batch_initialize_solver_state(byref(problem), byref(self.params._c))
        if not state:
            raise RuntimeError("batch_initialize_solver_state failed (see stderr)")
        self._state = state
        self.num_variables, self.num_constraints, self.batch_size = n, m, K
        self._dependents = weakref.WeakSet()

    def __repr__(self):
        return "Solver(batch_size=%d, num_variables=%d, num_constraints=%d)" % (
            self.batch_size, self.num_variables, self.num_constraints)

    def _params(self, params, values):
        p = params if params is not None else self.params
        if values:
            p = p.copy(**values)
        p.validate()
        return byref(p._c)

    def _check(self, status, name):
        if status != 0:
            raise ValueError("%s failed (see stderr)" % name)

    def optimize(self, params=None, **parameters):
        """Solve from the current iterates until every instance stops; keyword arguments change parameters
        for this call.
        """
        _lib.batch_optimize(self._state, self._params(params, parameters))

    def iterate(self, num_iterations, check_termination=False, params=None, **parameters):
        """At least num_iterations more iterations of the current solve, in whole windows of
        termination_evaluation_frequency, with restarts; returns the number of active instances.
        """
        p = self._params(params, parameters)
        return _lib.batch_iterate(self._state, p, int(num_iterations), bool(check_termination))

    def begin_solve(self):
        """Begin a new solve at the current iterates: statuses and counts reset, primal weights kept."""
        _lib.batch_begin_solve(self._state)

    def run_pdhg_iterations(self, num_iterations):
        """num_iterations plain PDHG iterations: no restarts, no termination checks."""
        _lib.batch_run_pdhg_iterations(self._state, int(num_iterations))

    def restart(self, mask=None):
        """Restart the instances with mask[k] (all if None) at their current PDHG point."""
        if mask is None:
            _lib.batch_perform_restart(self._state, None)
            return
        flags = np.ascontiguousarray(mask, dtype=np.uint8).reshape(self.batch_size)
        _lib.batch_perform_restart(self._state, flags.ctypes.data_as(POINTER(c_ubyte)))

    def update_constraint_bounds(self, lower=None, upper=None):
        """New constraint bounds (None: no bound); the matrix, the scaling and the iterates stay."""
        (lo, up), shared = _batch_vectors([lower, upper], self.num_constraints, self.batch_size,
                                          ["lower", "upper"])
        (lo, lo_p), (up, up_p) = _doubles(lo), _doubles(up)
        self._check(_lib.batch_update_constraint_bounds(self._state, lo_p, up_p, shared),
                    "batch_update_constraint_bounds")

    def update_variable_bounds(self, lower=None, upper=None):
        """New variable bounds (None: no bound); the matrix, the scaling and the iterates stay."""
        (lo, up), shared = _batch_vectors([lower, upper], self.num_variables, self.batch_size,
                                          ["lower", "upper"])
        (lo, lo_p), (up, up_p) = _doubles(lo), _doubles(up)
        self._check(_lib.batch_update_variable_bounds(self._state, lo_p, up_p, shared),
                    "batch_update_variable_bounds")

    def update_objective(self, objective=None):
        """A new objective (None: zero); the matrix, the scaling and the iterates stay."""
        (c,), shared = _batch_vectors([objective], self.num_variables, self.batch_size, ["objective"],
                                      finite=True)
        c, c_p = _doubles(c)
        self._check(_lib.batch_update_objective_vector(self._state, c_p, shared), "batch_update_objective_vector")

    def set_start(self, primal=None, dual=None):
        """Begin a new solve at these points (1-D: the same for every instance); None keeps that side."""
        points = []
        for value, length, name in ((primal, self.num_variables, "primal"), (dual, self.num_constraints, "dual")):
            if value is not None and np.ndim(value) == 1:
                value = np.broadcast_to(np.asarray(value, dtype=np.float64), (self.batch_size, np.size(value)))
            (value,), _ = _batch_vectors([value], length, self.batch_size, [name], finite=True)
            points.append(_doubles(value))
        (x, x_p), (y, y_p) = points
        self._check(_lib.batch_set_start(self._state, x_p, y_p), "batch_set_start")

    def solution(self):
        """The current PDHG points in the original space: x (batch_size, n), y (batch_size, m)."""
        x = np.empty((self.batch_size, self.num_variables))
        y = np.empty((self.batch_size, self.num_constraints))
        _lib.batch_get_solution(self._state, x.ctypes.data_as(_P_DOUBLE), y.ctypes.data_as(_P_DOUBLE))
        return x, y

    def residuals(self):
        """The residuals of the PDHG points: a dict of arrays of length batch_size."""
        res = (_Residual * self.batch_size)()
        _lib.batch_compute_residual(self._state, res)
        return {name: np.array([getattr(r, name) for r in res]) for name, _ in _Residual._fields_}

    def result(self):
        """The solutions, statuses and residuals of the instances."""
        x, y = self.solution()
        r = self.residuals()
        return Result(
            x=x,
            y=y,
            status=self.termination_reasons(),
            iterations=self.iteration_counts(),
            primal_objective=r["primal_objective_value"],
            dual_objective=r["dual_objective_value"],
            relative_primal_residual=r["relative_primal_residual"],
            relative_dual_residual=r["relative_dual_residual"],
            relative_gap=r["relative_objective_gap"],
        )

    def termination_reasons(self):
        """The status of every instance after the last solve, as names in TERMINATION_REASONS."""
        codes = np.empty(self.batch_size, dtype=np.int32)
        _lib.batch_get_termination_reason(self._state, codes.ctypes.data_as(_P_INT))
        return [TERMINATION_REASONS[c] for c in codes]

    def iteration_counts(self):
        """The iteration at which every instance stopped (0 while it runs)."""
        counts = np.empty(self.batch_size, dtype=np.int32)
        _lib.batch_get_iteration_count(self._state, counts.ctypes.data_as(_P_INT))
        return counts

    @property
    def total_count(self):
        """The iterations of the current solve."""
        return _lib.batch_get_total_count(self._state)

    @property
    def step_size(self):
        """The step size before the primal weight (the smallest over the instances)."""
        return _lib.batch_get_step_size(self._state)

    @property
    def max_singular_value(self):
        """The largest singular value of the rescaled matrices."""
        return _lib.batch_get_max_singular_value(self._state)

    def step_sizes(self):
        """The step size of every instance (all equal with a shared matrix)."""
        v = np.empty(self.batch_size)
        _lib.batch_get_step_sizes(self._state, v.ctypes.data_as(_P_DOUBLE))
        return v

    def max_singular_values(self):
        """The largest singular value of the rescaled matrix of every instance."""
        v = np.empty(self.batch_size)
        _lib.batch_get_max_singular_values(self._state, v.ctypes.data_as(_P_DOUBLE))
        return v

    def primal_weights(self):
        """The current primal weight of every instance."""
        w = np.empty(self.batch_size)
        _lib.batch_get_primal_weight(self._state, w.ctypes.data_as(_P_DOUBLE))
        return w

    def set_primal_weights(self, weights):
        """Primal step size step_size / w_k and dual step size step_size * w_k."""
        w = np.ascontiguousarray(np.broadcast_to(np.asarray(weights, dtype=np.float64), (self.batch_size,)))
        if not (np.isfinite(w).all() and (w > 0).all()):
            raise ValueError("primal weights must be finite and positive")
        _lib.batch_set_primal_weight(self._state, w.ctypes.data_as(_P_DOUBLE))

    def reset_primal_weight(self):
        """The primal weights of the setup, PID terms cleared."""
        _lib.batch_reset_primal_weight(self._state)

    def close(self):
        """Free the GPU state."""
        if getattr(self, "_state", None):
            for dependent in list(self._dependents):
                dependent.close()
            _lib.batch_pdhg_solver_state_free(self._state)
            self._state = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def solve(
    A,
    objective=None,
    variable_lower=None,
    variable_upper=None,
    constraint_lower=None,
    constraint_upper=None,
    batch_size=None,
    params=None,
    matrix_values=None,
    **parameters,
):
    """Solve a batch once (the arguments of Solver) and return its Result."""
    with Solver(A, objective, variable_lower, variable_upper, constraint_lower, constraint_upper, batch_size,
                params, matrix_values, **parameters) as solver:
        solver.optimize()
        return solver.result()
