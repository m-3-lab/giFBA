# Plan: viability-aware shared cap (`SharedCap`) in `gifbaObject`

For the Claude Code session working in `giFBA`. It follows on from `PLAN.md`,
whose loop, cap registry, push-up step and per-metabolite limit are already
committed. This plan implements the "Shared Cap Function" in
`supplement_oc_uc.tex`.

Scope: `package/gifba/gifba_object.py` and `package/tests/`. Follow `CLAUDE.md`,
which covers type hints, Google docstrings, the GLPK pin, and the
`readable-code-style` skill. Run tests with `PYTHONPATH=package`.

Same rules as before:
- Do not commit until Ryan has reviewed the diff.
- If any golden value moves, fluxes or metadata, stop and show Ryan the
  before/after values with the reason before re-measuring or committing.

## 0. Current state (checked 2026-12-16)

- **Already in the working tree, uncommitted:** `_sim_fba` zeroes an
  organism's row when it is infeasible or grows below `GROWTH_MIN_OBJ` (the check is now `>=`).
  Commit that first, on its own, after Ryan reviews it.
- **Not implemented yet:** the minimum viable uptake LP, the exclusion loop, and
  enforcing exclusions. `_waterfill_cap` is still plain water-filling, used by
  `_optim_method_x` (push-down) and by the refill in `_apply_oc_action`.

## 1. Problem

An organism with a maintenance requirement (for example an ATPM lower bound)
cannot grow below some minimum uptake $m_{i,j}$ of metabolite j. Its uptake as
a function of the cap is a step: 0 below $m_{i,j}$, and $\min(X, u_{i,j})$
above it. Plain water-filling assumes the response is continuous. It can set a
cap below $m_{i,j}$, which makes the organism infeasible. The organism is then
zeroed, j looks under-used, push-up lifts the cap, the organism comes back, the
refill sets the same cap, and this repeats until `oc_max_reruns`.

Reproduction (two organisms, `a = (0.5, 0.5)`, 6 of A):
- `o1` has `EX_A → TR → A_c`, `BIO: A_c →`, and `ATPM: A_c →` with lb 7.
- `o2` is the same without ATPM.
- Before the zeroing fix, this case hit the re-run limit and reported o1 growing
  while the community took up 1.5× the medium.

## 2. Design

### 2.1 Exclusions must be enforced, not just left out of the sum

This matters and is easy to miss. After o1 is excluded, the shared cap rises
to 12. If o1 still sees that cap, it can grow again (12 ≥ 7), the community
overconsumes, and the loop restarts. An excluded organism must be **barred
from j** for the rest of the iteration: its lower bound on j is set to 0.

- Add `self._oc_excluded: dict[str, set[int]]`, mapping an exchange ID to the
  model indices barred from it. Reset it at the start of each iteration with
  `_oc_caps`.
- `_set_cap(ex_idx, cap, env_flux, excluded)` sets column `ex_idx` of
  `_env_scaling_factors` to `cap / env_flux` for included organisms and to 0
  for excluded ones. It also records `_oc_excluded[ex_id] = excluded`.
- `_lift_cap(ex_idx)` also clears `_oc_excluded[ex_id]`. The probe must see
  every organism's uncensored demand, including organisms that were excluded.
  The refill then decides exclusions again.

### 2.2 Minimum viable uptake LP

New method:

`_min_viable_uptake(model_idx: int, ex_id: str) -> float`

- `with model:` (so every change is reverted):
  - Open the j exchange: set `lower_bound = -1000` for every model. Every other bound stays as `_set_env` last set it,
    including caps on other metabolites.
  - Require growth: the objective reaction (`self.objective_rxns[model_idx]`)
    gets `lower_bound = GROWTH_MIN_OBJ`. No margin is needed: `_sim_fba` now
    accepts `growth >= GROWTH_MIN_OBJ` (Ryan's working-tree change, to be
    committed with the zeroing change).
  - Set the objective to maximise the j exchange flux. Uptake is negative, so
    this minimises uptake.
  - `slim_optimize(error_value=None)`. If infeasible, return `np.inf`: the
    organism cannot grow at any uptake of j. Otherwise return
    `max(0.0, -value)`.
- Count every call in `simulation_count` (`self.simulation_count += 1`), feasible
  or not. Ryan wants `simulation_count` to show the total LP work needed to
  reach the solution. Do not route this through `_sim_fba`. Increment the
  counter directly in `_min_viable_uptake`.
- Compute it only for organisms with demand `u_ij > 0`. Organisms that do not
  take up j get `m = 0`.

### 2.3 `SharedCap` as a pure function

New module-level function, next to `_waterfill_cap`:

`_shared_cap(demand_per_gram, rel_abund, supply, min_uptake) -> tuple[float, set[int]]`

1. `included = {i : demand_i > 0}`.
2. Loop:
   - `X = _waterfill_cap(demand[included], a[included], supply)`
   - `bad = {i in included : min_uptake_i > X + tol}`
   - If `bad` is empty, stop. Otherwise remove `argmax_{i in bad} min_uptake_i`
     from `included`.
3. If `included` becomes empty, return `X = 0` and exclude everyone who wanted
   j. Nobody can live on this supply.
4. Return `(X, excluded)`, where `excluded` is the organisms with demand that
   were removed.

Notes:
- Excluded organisms are not re-admitted, even if X later rises above their
  `m`. The supplement says this; keep it deterministic.
- `tol = 10**-oc_rounding`.
- `_waterfill_cap` stays unchanged and keeps its tests.

### 2.4 Call sites

- **Push-down, `optim`:** `_optim_method_x` computes `m` for the demanding
  organisms (bounds are already set by the last `_solve_models`), then calls
  `_shared_cap`. It returns `(ex_idx, X, excluded)`. The action dict gains
  `excluded`.
- **Refill:** after the probe, compute `m` under the probe bounds (j is lifted,
  so it is the same as above). Call `_shared_cap` on the probe demands, then
  `_set_cap(..., excluded)`.
- **Newton push-down:** leave `_newton_method_x` unchanged and pass
  `excluded = set()`. If Newton sets a cap below someone's `m`, that organism is
  zeroed, the cap becomes stale, push-up lifts it, and the refill uses
  `_shared_cap`. It self-corrects at the cost of extra re-runs. Report the
  re-run counts to Ryan; do not redesign Newton here.
- **Stale test in `_check_overconsumption`:** "held at cap" stays
  `uptake >= X - tol` over all organisms. Excluded organisms sit at 0, so they
  never count as held. No change is needed, but add a comment saying so.
- **Log:** add `excluded` (a list of model indices) to each `oc_log` entry.

## 3. Implementation order

1. Commit the existing zeroing change on its own, after Ryan reviews it.
2. Write the failing tests (§4).
3. Add `_shared_cap` with its unit tests. It is pure, so no model is needed.
4. Add `_min_viable_uptake`, the `_oc_excluded` registry, and the
   `_set_cap`/`_lift_cap` changes.
5. Wire up push-down and refill (§2.4). Run the toy suite. Golden values should
   not move, because the bundled toys have no maintenance bounds, so `m` is
   tiny and nobody is excluded. The exception is `simulation_count`, which
   **will** rise for the toys that overconsume (`3_competition`, `4_1`, `4_2`,
   `4_4`). Each cap computation adds one LP per demanding organism. Fluxes,
   objectives, the env fixed point, `iter_converged` and `periodicity` must not
   move. Show Ryan the old and new `simulation_count` per toy and get approval
   before re-measuring (rule above).
6. Update the docstrings of `_flux_function`, `_check_overconsumption`,
   `_apply_oc_action` and the class.

## 4. Tests (`package/tests/test_overconsumption.py`)

Build the ATPM toy in code (§1), with GLPK and pFBA.

| test | setup | expected |
|---|---|---|
| infeasible at fair share | ATPM lb 7 on o1, A = 6, a = (.5, .5) | o1 BIO = 0; o2 per-gram BIO = 12; A ratio = 1; o1 excluded in `oc_log`; no `UserWarning` |
| feasible at fair share | ATPM lb 4 | per-gram BIO (2, 6); nobody excluded |
| nobody viable | ATPM lb 7 on both | both 0; no warning, no re-run limit hit |
| no maintenance | existing stale A/B cases | unchanged (8, 12, 8) and (8, 8, 12) |

Unit tests for `_shared_cap`:
- `u = (12, 12)`, `a = (.5, .5)`, `S = 6`, `m = (7, 0)` → `(12, {0})`
- `m = (4, 0)` → `(6, set())`
- `m = (7, 7)` → `(0, {0, 1})`
- Three organisms where excluding the largest `m` is enough to rescue the
  others: check that only that one is excluded.

Unit test for `_min_viable_uptake`: on the ATPM-7 model with nothing else
limiting, `m ≈ 7 + GROWTH_MIN_OBJ` (to `1e-6`).

## 5. Out of scope (ask Ryan)

- Re-admitting excluded organisms once X rises above their `m`.
- Guaranteeing viable organisms their `m` before water-filling. This is the
  "keep o1 alive" alternative, which breaks equal per-gram shares.
- Changing Newton so that it is viability-aware itself.

## 6. Done when

- `PYTHONPATH=package pytest package/tests/test_toy_models.py package/tests/test_overconsumption.py`
  passes. The golden values are unchanged, or each change was approved by
  Ryan.
- The summary for Ryan lists:
  - the re-run counts for the ATPM toys with `optim` and `newton`
  - any golden value that moved
  - how many extra LPs `_min_viable_uptake` adds on one real community run, if
    a quick one is available
