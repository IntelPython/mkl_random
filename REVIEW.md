# Review instructions for mkl_random

## Severity in this repository
- **Critical**: garbage or uninitialized output (items 1, 2); out-of-bounds access in `src/` or in
  `set_state`/`get_state`; a data race or deadlock on a shared generator; a wrong distribution
  (shifted support, wrong method constant).
- **High**: an undocumented seeded-stream change (item 4); a NumPy-compatibility break in `interfaces/` or the
  public API with no deprecation; a regression test that also passes on master (item 7); an integer path that
  hangs or fails for an unsupported BRNG (item 3); a packaging change that breaks `pip check`, the conda build
  or the MSVC branch of `meson.build`; a user-visible change with no CHANGELOG entry.
- **Medium**: stale docstrings; a wrong CHANGELOG link or inaccurate entry; scalar fast-path overhead; an
  unchunked large allocation; workflow hardening gaps (action not SHA-pinned with a matching version comment,
  write token on `pull_request`, missing `timeout-minutes`).
- **Low (nit)**: wording, comment accuracy. At most 3 low findings per review.

## Always check
1. A new or changed MKL VSL call (`vdRng*`, `viRng*`, `vsl*`) reachable, on any path (scalar, array, or via
   another distribution), by a value MKL rejects (`lam == 0`, `p == 0`, `p == 1`, NaN, empty `mean`). The
   output comes from `np.empty`, so a rejected call returns garbage. `assert(err == VSL_STATUS_OK)` is not a
   check: `meson.build` passes `-DNDEBUG`.
2. A VSL call whose element count (what MKL writes: `n * dim` for multinormal, `n * k` for multinomial) can
   exceed `MKL_INT_MAX`. In chunk loops, any post-pass (such as geometric's `+1`) must cover every chunk.
3. New `viRngUniformBits32/64` use without a fallback for `VSL_RNG_ERROR_BRNG_NOT_SUPPORTED` (returned for
   `WH`, `MCG31`, `R250`, `MRG32K3A`; an unchecked retry loop hangs). Tests must cover `_ALL_BRNGS`.
4. A change to what a fixed seed produces (MKL method, draw count, draw order, or reconstruction such as
   `low + u*(high-low)`) whose CHANGELOG entry does not name the affected functions and paths and say which
   paths are unchanged.
5. Behaviour that differs from legacy `numpy.random`; name the NumPy behaviour. E.g. support (geometric starts
   at 1), Python scalar vs 0-d array, dtype, boundary values NumPy accepts (`logseries(p=0)`), `size=()` with
   array bounds.
6. A fix in one member of a family not applied to the siblings: ICDF/BoxMuller/BoxMuller2 kernels, `randint`
   and `randint_untyped`, scalar and array-parameter paths, `__init__` and `seed`.
7. A regression test that would pass without the fix: a constant parameter array (`scale * x.flat[0]`), only
   finite/in-range checks, only the default `method=`, no mix of valid and boundary values in one array, no
   `size=None`/0-d case or dtype max+1 bound, small sizes for a large-count bug (ask for the manual large-size
   check in the PR), or `assert_array_equal` without `strict=True` when dtype matters. Tests seed every
   generator and have no timing assertions.
8. NumPy-2-only names (`np.long`) in runtime code: `pyproject.toml` allows `numpy>=1.26.4` but no CI job runs
   below NumPy 2. Code assuming C `long` is 64-bit (it is 32-bit on Windows).
9. A narrow-dtype range (`hi - lo` for int8/int16) computed in a wider signed type and not cast back to the
    unsigned type (the cause of past out-of-range randint values).
10. A change to accepted arguments (stricter validation, new `ValueError` or warning) or return type with no
    CHANGELOG line, even as a bug fix.
11. A new public name missing from `__all__` (`mkl_random/__init__.py` or `interfaces/numpy_random.py`), the
    interfaces README, the docs or a test; a removed or renamed public name with no deprecation path and CHANGELOG line.
12. A `perf:` PR without before/after timings and a statement that seeded output is unchanged.

## Do not report
- Anything a `.pre-commit-config.yaml` hook checks (black, isort, flake8, clang-format, cython-lint, codespell,
  pylint errors, shellcheck, actionlint, gitleaks, whitespace).
- Copyright years in file headers.
- Requests for tests of private helpers (`choose_method` and similar).
- Duplicate CI scripts across the IntelPython mkl_* repositories; each carries its own on purpose.
- Follow-ups the author scoped to a named later PR or issue, unless this change introduces the regression or
  leaves an unfixed sibling of the bug it fixes.
- Missing tests on PRs that change only CI, workflows, docs or agent-guidance files.
- A failing internal `CI` check (cicd.intel.com) without logs: say once it cannot be assessed.
- Dependabot and pre-commit autoupdate bumps, beyond checking each SHA matches its version comment.
- Formats already correct: the CHANGELOG date `MM/DD/YYYY`; `meson >=1.8.3` and `meson-python >=0.16.0` are
  different packages.

## Evidence bar
- Cite file:line for every behavioural claim. For numerical claims, give the failing input (seed, parameters,
  dtype, `brng`, `method`) and observed vs expected value.
- A NumPy-incompatibility claim names the `numpy.random.RandomState` behaviour it differs from.
- An MKL-limit or BRNG claim names the MKL routine and the BRNG or count that triggers it.
- A wrong-distribution claim says what test would show it (e.g. the draw count at which a chi-square test
  against the exact pmf detects it); never assert bias from a few samples.
