# batchPDHG

Solve many linear programs at once on one GPU, and keep the solver alive to change the data and go on.

```text
min  c_k^T x   s.t.   lc_k <= A_k x <= uc_k,   lv_k <= x <= uv_k,   k = 1, ..., K
```

- **Batch.** The K problems share one sparsity pattern and run together: each PDHG step does one sparse
  matrix times a block of K vectors. Each problem keeps its own step size, restarts and stopping test.
  Each piece of data (objective, bounds, matrix values) is either shared by all problems or given per
  problem.
- **Flexible control.** A `Solver` keeps the problem and the iterates on the GPU. Between solves you can
  change the bounds or the objective, set a starting point, run a fixed number of iterations, or look at
  the residuals, then continue from where you stopped, with no new setup.

## Install

Linux, an NVIDIA GPU with a CUDA 12 driver, Python 3.9 or newer.

```bash
pip install batch-pdhg   # the CUDA libraries come from NVIDIA's pip packages
pip install .            # from source, needs nvcc and CMake 3.24 or newer
```

## Example

```python
import numpy as np
import scipy.sparse as sp
import batch_pdhg as bp

rng = np.random.default_rng(0)
m, n, K = 200, 300, 64
A = sp.random(m, n, density=0.05, random_state=0, format="csr") + sp.eye(m, n, format="csr")
c = rng.uniform(-1.0, 1.0, n)                    # 1-D: shared by all problems
b = (A @ rng.uniform(0.0, 1.0, (n, K))).T - 0.5  # (K, m): one row per problem

# min c^T x  s.t.  b_k <= A x <= b_k + 1,  0 <= x <= 1
result = bp.solve(A, c, 0.0, 1.0, b, b + 1.0)
result.status, result.x, result.primal_objective  # K statuses, (K, n) solutions, K objectives

with bp.Solver(A, c, 0.0, 1.0, b, b + 1.0) as solver:
    solver.optimize()
    solver.update_constraint_bounds(b + 0.05, b + 1.05)
    solver.optimize()                            # goes on from the last iterates
    solver.update_objective(c + 0.05 * rng.standard_normal((K, n)))  # now one objective per problem
    x, y = solver.solution()
    solver.set_start(x + 0.01, y)                # or start from your own point
    while solver.iterate(1000, check_termination=True) > 0:  # run in chunks, look in between
        print(solver.residuals()["relative_objective_gap"].max())
```

The arguments are the matrix, the objective, the variable bounds and the constraint bounds. A vector is a
number, a 1-D array (shared) or a `(K, length)` array (per problem); `None` means a zero objective or no
bound. Problems with different matrix values on one pattern take
`matrix_values=bp.pattern_values(A, [A_1, ..., A_K])`. Parameters such as tolerances and limits are
keyword arguments; `bp.Parameters.names()` lists them. More in [python/examples](https://github.com/HongpeiLi/batchPDHG/tree/main/python/examples).

## C API

[include/batch_pdhg.h](https://github.com/HongpeiLi/batchPDHG/blob/main/include/batch_pdhg.h) is the C interface, which the Python package calls.

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=native && cmake --build build -j
./build/test_batch_pdhg
```

## Citation

If you use batchPDHG, please cite it ([CITATION.cff](https://github.com/HongpeiLi/batchPDHG/blob/main/CITATION.cff)):

```bibtex
@software{li2026batchpdhg,
  author  = {Li, Hongpei},
  title   = {{batchPDHG}: Batched {PDHG} Iterations on the {GPU}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/HongpeiLi/batchPDHG}
}
```

## License

Apache-2.0, see [LICENSE](https://github.com/HongpeiLi/batchPDHG/blob/main/LICENSE). Some source files are derived from cuPDLPx (Apache-2.0) and say so in
their headers.
