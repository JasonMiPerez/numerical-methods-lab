# Numerical Methods Lab

**Small algorithms with visible residuals.** Python tensor/matrix factorization
and a C++ linear-system solver, developed from Jason Perez's earlier CPD,
Gaussian-elimination, and SVD projects.

| Module | What it demonstrates | Correctness check |
| --- | --- | --- |
| CP-ALS | Tensor unfolding, Khatri-Rao products, least-squares updates | Reconstruct known real/complex rank-one tensors; check zero and rank-above-mode-size inputs |
| SVD | NumPy's reduced factorization and complex conjugation convention | Reconstruct a nonuniform rectangular matrix |
| C++ RREF | Partial pivoting, ranks, free variables and row-operation traces | Unique/zero/dependent/inconsistent/fractional systems and residuals |

## Quick start

Python 3.10+, NumPy, and a C++17 compiler are sufficient. No datasets or GPU needed.

```sh
python3 -m pip install -r requirements.txt
python3 tensor_methods.py
python3 -m unittest -v
```

The tensor demo reports a converged rank-one fit and reconstruction errors near
floating-point roundoff. Tests compile the C++ program into a temporary directory;
if no compiler is installed, that test class is explicitly skipped.

To use the C++ program directly:

```sh
c++ -std=c++17 -O2 gaussian.cpp -o gauss
./gauss --trace < examples/unique.txt
./gauss < examples/zero.txt
```

Input is `m n` followed by **m augmented rows**, each with n coefficients and
one right-hand-side value. The first example solves `2x1+x2=5`, `x1-x2=1` and
prints `x1 = 2`, `x2 = 1`. The zero example prints both variables as zero.
Free variables are written as parameters (`x2 = t2`), and both `rank(A)` and
`rank([A|b])` are printed. `--trace` retains the original project's educational
row-operation view.

## What changed from the earlier tools

- CP-ALS handles zero tensors, supplies seeded columns when the requested rank
  exceeds available HOSVD vectors, preserves complex inputs, and retains the best
  observed residual. Rank search tries increasing ranks and retains its best fit.
- Gaussian elimination replaces the integer-style GCD loop on floating-point
  entries with partial pivoting. It fixes zero-solution formatting, validates
  input, and distinguishes coefficient rank from augmented rank.
- SVD is an importable helper. For complex inputs its final factor is `V^H`,
  not a plain transpose.

## Limits

CP-ALS is nonconvex: initialization, tolerance and iteration budget matter.
The rank search finds a fit meeting a requested tolerance; it does **not** prove
the minimum tensor rank. Dense arrays and SVD/least-squares calls suit small
educational examples, not large sparse tensors.

The C++ solver normalizes each equation by its largest coefficient and uses
an absolute `1e-10` pivot/zero tolerance on the resulting system. Numerical rank
is tolerance-dependent; severely ill-conditioned or badly scaled systems need
a mature numerical library and error analysis. It is not an exact-arithmetic solver.

Jason Michael Perez's existing MIT license is retained. These are standard
numerical methods, not new algorithms. The refactor, tests, and documentation
were prepared with OpenAI Codex assistance. See [provenance](PROVENANCE.md).
