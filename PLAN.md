# Plan: Newton root finder for the shared cap (`oc_method="newton"`)

For the Claude Code session working in `giFBA`. Background and measurements are in `DESIGN.md` (same folder).
Scope: `package/gifba/gifba_object.py` and `package/tests/`. Follow `CLAUDE.md` (type hints, Google
docstrings, GLPK pin, `readable-code-style`). Run tests with `PYTHONPATH=package`.

Rules:
- **Keep `oc_method="optim"` exactly as it is.** It stays the default and the reference; Ryan will remove it later.
  No change to `_optim_method_x`, `_waterfill_cap`, `_shared_cap` or `_min_viable_uptakes`.
- No golden value may move. Optim is untouched, so if any golden test fails, stop and show Ryan.
- Do not commit until Ryan has reviewed the diff.

## 1. Goal

`oc_method="newton"` finds the same cap X and the same excluded organisms as optim at every correction, so caps,
exclusions, `oc_log`, and fluxes are identical. It differs in two ways:
1. X is found with a first-order Newton root finder on the water-fill residual, not brentq.
2. The minimum-viable-uptake LP (`_min_viable_uptake`) runs only for organisms the cap could make non-viable,
   so `simulation_count` can only be lower or equal.

A prototype (`scripts/proto.py`, monkeypatched onto a scratch copy) matched optim on all 12 toy cases and the
6 overconsumption communities: identical env/org fluxes, `oc_log` caps and exclusions, and correction counts.
LP solves (optim / newton): 4_2_coupling 19/17, 4_4_dynamical 21/20, stale_A 63/60, stale_B 63/60,
no_stale 39/36, all others equal.

## 2. Math

Residual for an included set S: `g(X) = sum_{i in S} a_i * min(X, u_i) - f`. Increasing, concave, piecewise linear.
Newton step from `X0 = max u_i`:

    slope(X) = sum_{i in S, u_i >= X} a_i
    X <- X - g(X) / slope(X)

Each step is exact on its linear piece, so the iteration ends on the root after a few steps (at most about one
per distinct demand). A step can land left of the root once; from there it climbs monotonically. Stop when the step
is below `1e-14 * max(1, X)`; cap the iterations at `len(u) + 2` as a guard.

Lazy viability: an organism that wants the metabolite grew at uptake `u_i` under the current bounds, so `m_i <= u_i`.
- If `u_i <= X + tol` it can never be "too low" (`m_i > X + tol`), so its LP is skipped.
- When the worst organism (largest `m`) is found, an organism with unknown `m` could only tie with it if
  `u_i >= worst - tol`; solve those LPs too before applying the tie rule. This keeps tie handling identical to
  `_shared_cap`.
- Cache `m_i` within one call, so each organism's LP runs at most once per cap or refill.

## 3. Code changes (`gifba_object.py`)

### 3.1 New module-level helpers (next to `_waterfill_cap` / `_shared_cap`)

`_newton_waterfill_cap(demand_per_gram, rel_abund, supply) -> float`
- Same contract as `_waterfill_cap`: negative demand counts as 0; return `max(u)` when supply covers all demand.
- Newton iteration from section 2.

`_newton_shared_cap(demand_per_gram, rel_abund, supply, min_uptake_fn: Callable[[int], float], tol) -> tuple[float, set[int]]`
- Same contract and loop as `_shared_cap`, with `_newton_waterfill_cap` and lazy `m` from `min_uptake_fn(model_idx)`.
- Sketch:

```python
wanting = [i for i in range(u.size) if u[i] > 0]
included = list(wanting)
known: dict[int, float] = {}
def m(i): ...  # cached call to min_uptake_fn
while included:
    cap = _newton_waterfill_cap(u[included], a[included], supply)
    too_low = [i for i in included if u[i] > cap + tol and m(i) > cap + tol]
    if not too_low:
        return cap, set(wanting) - set(included)
    worst = max(known[i] for i in too_low)
    for i in included:
        if u[i] >= worst - tol:
            m(i)                       # possible tie: needs its real m
    included = [i for i in included if known.get(i, 0.0) < worst - tol]
return 0.0, set(wanting)
```

### 3.2 `_newton_method_x`: rewrite

Same signature and return type as `_optim_method_x`: `(ex_idx, X, excluded)`. Pick `argmax` of the ratio,
`v_ij = max(0, -V_ij / a_i)`, then
`_newton_shared_cap(v, a, env[ex, 0], lambda i: self._min_viable_uptake(i, ex_id), 10**-self.oc_rounding)`.
Keep the verbose print in the same format as optim's.

### 3.3 One dispatcher for the shared cap, used by push-down and refill

Add `_shared_cap_for(ex_idx, demand_per_gram, supply) -> tuple[float, set[int]]`:
- `"newton"`: `_newton_shared_cap(...)` with the lazy LP callable.
- `"optim"`: `_min_viable_uptakes(...)` then `_shared_cap(...)` (today's code, moved here unchanged).

Use it in `_optim_method_x`, `_newton_method_x`, and the refill branch of `_apply_oc_action`, replacing the
`_min_viable_uptakes` + `_shared_cap` pair there. Optim's behavior and LP count stay the same.

### 3.4 `_check_overconsumption`

Delete the Newton special case (`ex_idx, cap = result; excluded = set()`). Both methods return the same tuple.
Simplest form: `solver = self._newton_method_x if self.oc_method == "newton" else self._optim_method_x`.
Update the docstring (step 1 no longer says "nobody excluded").

### 3.5 Remove the secant bookkeeping

- `run_gifba`: delete `self._ex_over` and `self._ex_over_dict` initialization.
- `_apply_oc_action`: delete `self._ex_over = None` and its docstring line.
- `_flux_function` / `_resolve` docstrings: drop "also reset by the Newton method". Keep `_is_rerun` and
  `_rerun_count`: the run loop and optim's verbose print use them.
- Old `_newton_method_x` body goes, including the broken `X_list`/`OC_list` debug prints.

### 3.6 Validation and docs

- Constructor: raise `ValueError` if `oc_method` is not `"optim"` or `"newton"` (today a typo silently runs optim).
  Check `test_validators.py` for the existing pattern.
- Class docstring: describe `"newton"` as "first-order Newton root finder on the water-fill equation, same result
  as optim, skips minimum-uptake LPs for organisms the cap cannot make non-viable".

## 4. Tests

`test_overconsumption.py`:
- `test_newton_waterfill_cap`: same parameters as `test_waterfill_cap`, against `_newton_waterfill_cap`.
- `test_newton_shared_cap`: same parameters as `test_shared_cap`, passing `lambda i: min_uptake[i]`.
- Property test (seeded `np.random.default_rng`, about 2,000 draws, 1 to 7 organisms, `m_i <= u_i`):
  `_newton_waterfill_cap == _waterfill_cap` within 1e-8; `_newton_shared_cap == _shared_cap` (cap and set);
  `min_uptake_fn` calls <= number of organisms wanting the metabolite.
- Parametrize the three-org and ATPM tests over `oc_method in ("optim", "newton")`.

`test_toy_models.py`:
- Replace `test_newton_method_matches_golden` with `test_newton_matches_optim`, over all `TOY_CASES` plus the
  overconsumption communities. Run both methods and assert: same `iter_converged`, `periodicity`, env/org
  final frames (abs 1e-6), same `oc_log` entries (exchange, action, excluded, X within 1e-6, ratios), same
  `_oc_caps` and `_oc_excluded`, and `newton.simulation_count <= optim.simulation_count`.
- Smoke test: `oc_method="newton", debug=True` runs one overconsuming toy case without error.
- `test_validators.py`: an unknown `oc_method` raises `ValueError`.

## 5. Order of work

1. Helpers (3.1) and their unit and property tests. Run `test_overconsumption.py`.
2. Dispatcher (3.3) with optim only. Run the full suite: everything must still pass, simulation counts unchanged.
3. New `_newton_method_x`, `_check_overconsumption` change, bookkeeping removal (3.2, 3.4, 3.5).
4. Integration tests (section 4). Full suite.
5. Validation and docstrings (3.6).
6. Show Ryan the diff and the optim/newton `simulation_count` table before committing.

## 6. Out of scope (noted for later)

- Removing `"optim"` (Ryan will do it later; then `_shared_cap_for` collapses to the Newton branch).
- Counting every LP in `simulation_count` (growth-check `slim_optimize`, failed checks, pFBA's second LP).
  Affects both methods equally; separate change.
