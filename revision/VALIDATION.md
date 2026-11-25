# Validation status

The four revised notebooks and the exact dependency manifest are committed for local
review. **Exact regeneration of every supplied numerical table has not been established.**
The run was stopped at the user's request; low-rank convergence and timing outputs
were not produced. The original ASTRA notebooks were not rerun. The validation below predates the
requested layout update: the new solvers and helpers have since replaced the old
root-level dependencies. The ASTRA notebook files themselves remain unchanged.

## Completed comparisons

Tests used Julia 1.11.7 on Linux x86_64, an AMD EPYC 9V74 with 9 visible virtual cores,
and OpenBLAS 0.3.27 (ILP64, dynamically selected Cooperlake kernel). There was one Julia
thread. The root notebook setup restores the BLAS thread counts recorded in the supplied
archive outputs: 1 for bounds, 7 for noise, TV and low-rank.

The comparison checks every entry, with `rtol=1e-8`, `atol=1e-10`:

| File | Result | Maximum absolute difference |
| --- | --- | ---: |
| `rev_01b_noise_1_residuals.dat` | FAIL | 1.559e-4 |
| `rev_01b_noise_1_errors.dat` | FAIL | 1.539e-1 |
| `rev_01b_noise_10_residuals.dat` | FAIL | 2.499e-3 |
| `rev_01b_noise_10_errors.dat` | FAIL | 2.423 |
| `rev_02_bounds_iterations.dat` | PASS | 2.402e-9 |
| `rev_02_bounds_rho.dat` | FAIL | 6.133e-2 |
| `rev_05_tv_residuals.dat` | PASS | 2.974e-12 |
| `rev_05_tv_errors.dat` | PASS | 3.802e-12 |
| `rev_05_cond_P.dat` | PASS | 3.481e-11 |
| `rev_08_residuals.dat` | NOT RUN to completion | — |
| `rev_08_errors.dat` | NOT RUN to completion | — |
| `rev_08_times.dat` | NOT RUN to completion | — |

See `validation.json` for mismatch counts and the locations and values of the largest
absolute differences. A passing tolerance comparison is not byte-for-byte equality.

## Investigation of differences

All retained computation cells were checked against the supplied archive and are
unchanged. Only the setup cells add the explicit archived BLAS thread counts. Solver
and problem implementations were retained, apart from omitting unused legacy solver
includes from the isolated module.

Across all four methods, the first ten artificial-problem relative error values agree
with the attached data to within 3.2e-16. Differences emerge later: for example, the
1% noise LSQR error first fails the stated tolerance at iteration 18, and the sketched
methods at iteration 24. This supports the reconstruction of the inputs and random
streams being correct. The artificial diagonal matrix has condition number
`1.1^511`, approximately 1.42e21. Roundoff amplified by finite-precision Krylov
recurrences is a plausible cause of the late differences, **but the precise cause has
not been established**. The bound sweep also becomes sensitive near its upper end.
The large late differences are not described as a successful match up to rounding.

Changing BLAS threads from 4 to the archived counts did not resolve the failures.
Additional noise probes using the Haswell and Zen OpenBLAS kernel selections, and the
`znver2` Julia CPU target, also failed to reproduce all entries. These probes did not
change the committed numerical implementation. The CPU, OS and BLAS configuration of
the reference runs would help investigate further.

The low-rank notebook completed initialization: the generated image had rank 2, 20%
missing pixels, 10% noise, and an adjoint check of approximately 1.4e-15. The numerical
comparison and measured timing run were not completed before interruption.

## Other verification

- Active references were extracted from `article_revised.tex` after removing unescaped
  `%` comments and TeX `comment` environments: 12 revised tables and 4 unchanged ASTRA
  tables. All 12 revised references are included in `reference/`.
- The Python runner and checker compile. The checker accepts the supplied tables when
  compared with themselves and rejects deliberately changed entries and missing rows.
  This is a checker smoke test, not evidence of numerical regeneration.
- Regenerated TV forward/adjoint operators agree with the direct implementations to
  approximately 1.1e-15. Their adjoint identity check was approximately 2.1e-18.
- The timing checker verifies schema, method order, finite nonnegative values and
  component sums. It intentionally cannot require measured wall-clock values to match
  those from another run or machine. No regenerated low-rank timings were available.

Run locally with the commands in `README.md`; `check_data.py` will continue to exit
nonzero for missing or mismatching outputs. The experiments never load reference
values to manufacture the regenerated tables.

## Repository layout update

The notebooks and project environment now live at the repository root. The revised
01b computation is merged into `Paper-01-NoiseLevel.ipynb`; the bounds and TV notebooks
are named `Paper-06-ResidualBounds.ipynb` and `Paper-07-Deblurring-TV.ipynb`. The two-bump notebook
is named `Paper-08-LowRankInpainting-TwoBumps.ipynb`. New solver and problem-helper implementations replace the old root
code. References remain in `revision/reference/`. This move did not change numerical
computation cells or the supplied reference data, and no numerical experiments were rerun for this layout update. Notebook computation
cells were compared with the archive, Julia syntax was parsed, Python scripts were
compiled, and a runner dry-run verified all four root paths and the root project.
The relocated checker also passed its reference-against-reference smoke check.
