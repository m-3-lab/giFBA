# Making `oc_method="newton"` match `optim` exactly

Status: exploration only. No package code changed. Checked against the working tree on Ryan's laptop
(`package/gifba/gifba_object.py`, mtime 2026-12-16), GLPK, all current tests passing.

## 1. What Newton does today, measured

I ran every toy case plus the overconsumption test communities with both methods
(`scripts/compare.py`, `scripts/logs.py`).

| case | final env & org fluxes | cap/exclusion log | LP solves (optim / newton) | corrections (optim / newton) |
|---|---|---|---|---|
| 1_x, 2_x (no overconsumption) | same | same | same | 0 / 0 |
| 3_competition | same | differs | 18 / 30 | 3 / 6 |
| 4_1_crossfeed_competition | same | differs | 24 / 40 | 4 / 8 |
| 4_2_coupling | same | differs | 19 / 31 | 3 / 6 |
| 4_4_dynamical | same | differs | 21 / 25 | 1 / 2 |
| stale_A / stale_B | same | differs | 63 / 108 | 9 / 18 |
| no_stale | same | differs | 39 / 84 | 6 / 15 |
| atpm 7/none (o1 must be excluded) | same | differs | 10 / 16 | 2 / 4 |
| atpm 4/none | same | differs | 12 / 18 | 2 / 4 |
| atpm 7/7 (nobody viable) | same | differs | 8 / 4 | 2 / 2 |

So Newton already reaches the same fixed point, but only because the shared push-up/refill
path (which is optim's `_shared_cap`) repairs every Newton cap. Example, `3_competition`:

```
optim : cap    X=10  r 2.0 -> 1.0
newton: cap    X=5   r 2.0 -> 0.5     <- Newton's guess, half the right value
        refill X=10  r 0.5 -> 1.0     <- optim's water-fill fixes it
```

## 2. Why it diverges

1. **The first secant point pairs the wrong X with the ratio.** On the first call Newton records
   `x_n = f_j / sum_i(V_ij / lb_ij)` and pairs it with the ratio observed in the *uncapped* solve.
   That ratio was produced by each organism's uncapped bound `f_j / a_i`, not by `x_n`. The secant
   through `(0, 0)` and `(x_n, r)` then gives `x_n / r`. In every case above `x_n` itself was the
   right cap, and dividing by `r` halves it (`r = 2`). Pairing `r` with the bound that actually produced
   it (`f_j / a_i`, equal across organisms only at equal abundance) would fix the equal-abundance cases,
   but not the general one, because the uncapped state has no single X.
2. **The secant is on the wrong curve.** Even with a correct first point, the ratio as a function of X
   is `sum_i a_i min(X, u_ij) / f_j`: piecewise linear, with a kink wherever an organism stops being
   capped. A secant through the origin is exact only when every organism is capped.
3. **No viability handling.** Newton never computes `m_ij` and never bars anyone. In `atpm 7/none` it caps
   at 3, both organisms die, and refill does the exclusion. In `atpm 7/7` it caps at 3, both die, nobody is
   "held at the cap", so no push-up fires: the fluxes happen to match, but `_oc_caps` holds 3 with no
   exclusions where optim holds 0 with `{0, 1}` excluded.
4. **Bookkeeping.** `_ex_over_dict`, `_ex_over` and `_rerun_count` resets exist only for the secant history
   (the reset block is duplicated). The `debug=True` branch reads keys `X_list`/`OC_list` that are never
   written, so `debug=True` with `oc_method="newton"` raises `KeyError`.

## 3. What "exactly the same" forces

Push-up, refill, freezing and logging are shared. So Newton gives identical caps, exclusions and fluxes
**if and only if every "cap" action it returns has the same X and the same excluded set as optim's**.
Optim's cap is defined by one equation on the demands of the current solve:

    sum_{i in S} a_i * min(X, u_ij) = f_j,   S = organisms kept after the viability exclusion loop.

Any method that solves that same equation with the same exclusion rule matches exactly. A method that
instead root-finds on the re-solved model response (re-solving all organisms at each trial X) cannot
match in general: cross-feeding coupling makes the measured response differ from `min(X, u_ij)` (that
gap is exactly what push-up exists for), and it costs a full community re-solve per step.

## 4. Proposed design (recommended)

**Newton = exact Newton's method on the water-fill residual, plus lazy viability checks.**

Residual `g(X) = sum_{i in S} a_i min(X, u_ij) - f_j`. It is increasing, concave and piecewise linear.
Start at `X0 = max_i u_ij` (where the uncapped solve sits) and step

    X <- X - g(X) / sum_{i in S: u_ij >= X} a_i

Because g is concave, the tangent lies above it, so a step can land at or left of the root (once), and from
there Newton climbs monotonically from the left. Because g is piecewise linear, each step is exact within a
linear piece, so it lands exactly on the root after a few steps (at most about one per distinct demand level).
Example: a = (0.5, 0.5), u = (8, 20), f = 6. X0 = 20 gives OC 2.33, X1 = 4 (left of the root, OC 0.67),
X2 = 6 (OC exactly 1). With every organism capped, the first step is
`f_j / sum a_i`, the closed form. No LP solves happen inside the loop.

Viability, lazily: an organism with `u_ij <= X` is not constrained by the cap, and since it grew at uptake
`u_ij` under the current bounds, `m_ij <= u_ij <= X`. So it can never be "too low", and its `m_ij` LP is not
needed. Only organisms the cap binds (`u_ij > X`) need `_min_viable_uptake`. X only rises as organisms are
excluded, so that set only shrinks; each organism's LP runs at most once per cap action. The exclusion rule
(drop the largest `m_ij` and its ties, never re-admit) is unchanged.

Checks (`scripts/check_b.py`, 20,000 random communities of 1 to 7 organisms):
- Newton cap equals `_waterfill_cap` (brentq) on every draw, within 1e-8; at most 5 Newton steps.
- Lazy exclusion gives the same (X, excluded) as `_shared_cap` on every draw, using 42,098 instead of 71,918
  `m_ij` LPs (41% fewer in that random mix; the saving depends on how many organisms the cap binds).

What changes in the code:
- `_newton_method_x` returns `(ex_idx, X, excluded)` like `_optim_method_x`; `_check_overconsumption` drops the
  Newton special case that forces `excluded = set()`.
- A `_newton_shared_cap(demand, rel_abund, supply, min_uptake_fn, tol)` helper replaces `_shared_cap` for Newton,
  taking a callable so `m_ij` is solved on demand. The refill in `_apply_oc_action` uses the selected method's
  helper, so Newton's refills are lazy too.
- Delete `_ex_over_dict`, `_ex_over`, the secant history, the duplicated reset block and the broken debug print.
- `simulation_count` keeps counting every `m_ij` LP, so Newton's lower count is real saved work.
- Tests: extend `test_newton_method_matches_golden` to all toy cases and the overconsumption communities, and
  compare the full `oc_log` (exchange, action, X, excluded) and `_oc_caps`/`_oc_excluded`, not only the fixed point.
  Add a unit test that `_newton_shared_cap` equals `_shared_cap` on the parametrized cases in `test_shared_cap`.

Expected effect: identical results to optim, with `simulation_count` equal to optim's minus the skipped `m_ij` LPs
(on the toy cases, organisms the cap does not bind; in atpm 7/7, none skipped).

## 5. Open choice for Ryan

The lazy `m_ij` saving is independent of the root finder. If optim also gets it, the two methods differ only in
brentq vs Newton for X, which is microseconds either way, and keeping both mostly adds maintenance. If Newton keeps
it alone, Newton is the "same answer, fewer LPs" method. Options:
1. Newton gets Newton-on-water-fill + lazy viability; optim unchanged (recommended for now: optim stays the
   reference the golden values were measured with).
2. Same, and also give optim the lazy viability (then consider merging the two methods).
3. Model-in-the-loop Newton (re-solve per step). Usually the same fixed point, but not the same caps/exclusions,
   and more LP solves.

## 6. Side note on `simulation_count`

`_sim_fba` counts one solve per organism only when growth clears `GROWTH_MIN_OBJ`. The `slim_optimize` growth
check is never counted, failed checks are not counted, and pFBA's two LPs count as one. If the count should
reflect every LP solve, that is a separate small change that affects both methods equally.
