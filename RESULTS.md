# NIFTY 0-DTE Gamma-Blast Strategy — Results

**Final verdict (unbiased, after 4 modeling approaches): the data foundation,
backtester and research framework are built and validated, but NO model
demonstrates a profitable, out-of-sample edge over random entries under realistic
costs. Predicting 0-DTE gamma-blast onset one minute ahead from trade-print + OI
data does not "prove" out — it "dies." Recommendation: kill this exact
formulation; the only credible next levers require *different information*
(quote/order-book, dealer gamma by strike) or a *different structure* (defined-risk
spreads to neutralise theta, not long-only). See §6.**

This is a deliberately skeptical, leak-checked evaluation — exactly the "prove or
die" standard requested. Numbers were not tuned against the held-out lockbox.

> **Round 2 (sequence models, ablations, cost stress) — summary at §6.** Four
> independent approaches all fail to beat random OOS: baseline LightGBM, +1-second
> microstructure features, flow-only (momentum dropped), and a causal GRU over
> 10-minute windows. The signal a dealer's gamma hedge emits is not recoverable
> from aggregated trade prints at this granularity.

---

## 1. What was built (and verified)

| Stage | Output | Status |
|------|--------|--------|
| Ingest (0-DTE filter) | 10,316 CSV / 356M ticks → **40M expiry-day rows, 254 MB** parquet, 9,186 contracts | ✅ |
| Bars + tick-rule CVD | **3.44M** 1-min bars (+1-sec bars), signed-volume/CVD, OI delta | ✅ |
| Synthetic spot (put-call parity) | 52/53 expiries, 100% valid minutes | ✅ matches Yahoo daily close to **0.1 pt** (median abs err) |
| Yahoo cross-check | daily OHLC saved; intraday **unavailable >60 days** (documented) | ✅ |
| Gamma-blast labels (triple barrier) | v2 base rate **1.91%**; onset target **0.58%** | ✅ |
| Causal feature store | 31 features × 570k ATM-tradable rows | ✅ leakage-tested |
| Custom backtester | event-driven, NSE cost model, convex exits | ✅ oracle/random validated |
| Walk-forward CV | expiry-level, purge-free (intraday labels), 9-expiry lockbox | ✅ |
| Baseline LightGBM | classifier (onset) + duration regressor | ✅ runs, **no edge** |
| Tests | costs, leakage, parity, oracle>random | ✅ 6/6 pass |

### Backtester is trustworthy (the key precondition)
- **Oracle** (perfect-foresight labels): +74% to +96% avg/trade, **Sortino 4.2** → wiring, fills, exits all correct. This is the performance ceiling.
- **Random** ATM 0-DTE entries (same costs/exits): **statistically flat** (Sortino ≈ 0, 90% CI includes 0). This is a real property of ATM 0-DTE: intraday gamma ≈ theta, so a random long is ~break-even before edge. **Random is therefore the benchmark the model must beat — not zero.**

### Synthetic underlying is essentially exact
Put-call parity (`S ≈ K + C − P`, median over nearby strikes) reproduces the
official NIFTY daily close to **0.1 points** (mean err 0.0, std 0.1). No external
intraday data needed; Yahoo intraday is unavailable for this period anyway.

---

## 2. The honest result

**Out-of-sample (held-out lockbox, last 9 expiries, never tuned on):**

| | trades | avg ret/trade | Sortino (trade) | 90% CI |
|--|--|--|--|--|
| **Model** | 20 | −8.7% | −0.219 | [−0.50, 0.10] |
| **Random** (same expiries) | 99 | −7.7% | −0.258 | [−0.46, −0.05] |

The model is **marginally less bad than random but statistically indistinguishable**
(overlapping CIs, only 20 trades). Across the dev walk-forward the chosen-threshold
Sortino CI also straddles zero and **flips sign across thresholds** — the signature
of no robust edge.

### Why the baseline fails (diagnosed, not hand-waved)
- **Feature importances are dominated by momentum/vol** (`mins_to_close`, `spot_rv`,
  `spot_accel`, `spot_ret`). The model recognises a blast *once it's underway*, so it
  enters at t+1 *after* the pop → buys the top, then theta + reversal erase it.
  Switching the target from "blast in progress" to **blast onset** helped but not
  enough — onset is genuinely hard to predict 1 minute ahead.
- **Trade prints lack the leading information** a gamma squeeze actually emits:
  no order book / bid-ask imbalance, no dealer-gamma positioning. CVD and OI (our
  best flow proxies) rank mid-pack and don't lead the move.
- **0-DTE is a buzzsaw**: average losing trade ≈ −25% to −35% in ~10 minutes. The
  bar for a *predictive* edge to clear costs + theta is very high.

---

## 3. Design decisions worth knowing (and their honesty caveats)

- **Costs were corrected mid-research** from a wildly pessimistic slippage model
  (0.5 × intrabar range — conflates volatility with spread) to a realistic
  spread-dominated model (≈2 ticks + 0.10 × range). This is a *legitimate*
  correction for the most liquid options on earth, and was re-validated: random
  stays ~flat, oracle stays strongly positive. Costs were **not** loosened to
  manufacture profit. **Sensitivity to this assumption is the single biggest swing
  factor** and should be stress-tested with real broker fills before any capital.
- **Exit policy** is intentionally convex (cut losers ~−30%, ride winners via a
  profit-armed trailing stop + CVD-flip + OI-unwind), grounded in option-buying
  theory, tuned on dev only.
- **Labels** were relaxed v1→v2 (k 2.5→2.0, gate 20%→15%) for event density, not
  for returns; both versions are kept.

---

## 4. Round 2 — sequence models, ablations, cost stress (all negative)

Every experiment scored OOS as **model vs random with identical costs/exits**.

| Experiment | Lockbox Sortino (trade) | vs Random | avg ret vs random | Verdict |
|---|---|---|---|---|
| Baseline LightGBM (all feats) | −0.22 | −0.26 | −8.7% vs −7.7% | no edge |
| + 1-second microstructure feats | −0.35 | −0.26 | −15.1% vs −7.7% | **worse** |
| Flow-only (momentum dropped) | −0.24 | −0.26 | −14.1% vs −7.7% | no edge |
| Causal GRU (10-min windows) | −0.18 | −0.26 | −15.7% vs −7.7% | no robust edge* |

\*The GRU's *daily* Sortino looked positive (+2.6) but its *trade* Sortino is
negative and its **validation set was uniformly negative at every threshold** —
the lone positive figure is premium-size weighting over just 9 lockbox days, not
edge. Reported honestly, not cherry-picked.

**Cost stress-test** (`scripts/cost_sensitivity.py`): oracle stays strongly
positive (78%→72% avg as slippage 1×→2×), random degrades (−5%→−8.7%). The cost
model is sound — the failure is purely predictive, not a cost artefact.

**Consistent finding across 4 approaches:** the model's momentum features make it
enter *after* the premium inflates (worse than random for a buyer); flow/OI carry
no leading signal; temporal structure over 1-min or 1-sec windows adds nothing.
**The information a dealer's gamma hedge emits is not recoverable from aggregated
trade prints + OI at this granularity.**

## 5. Recommendation (prove-or-die)

**Kill the 1-minute, long-only, 0-DTE blast-*prediction* thesis.** It does not beat
random OOS. Credible directions, in order, require a *different* edge — not more
tuning of the same one:
1. **Different information**: live quote/order-book (bid-ask imbalance, queue),
   and **dealer gamma by strike** (OI-by-strike × BS gamma → the actual squeeze
   driver). Without these we are blind to the mechanism.
2. **Different structure**: defined-risk **debit spreads** to neutralise the theta
   that dominates long 0-DTE P&L; or a regime *filter* (trade only the rare
   high-conviction expiry-afternoon setups) rather than a per-minute classifier.
3. **Different objective**: the validated exit policy + convex instrument is ~flat
   by itself; pair it with a genuinely predictive entry or abandon.

The **data foundation, backtester, labels and feature store are validated and
reusable** for any of the above — that infrastructure is the durable asset here.

---

## 6. Reproduce

```bash
python scripts/run_pipeline.py --stage all
# or stage-by-stage: ingest -> bars -> spot -> yahoo -> labels -> features -> validate -> model
pytest -q
```

Lake: `${NIFTY_LAKE_DIR}` (defaults to `data/lake`; set it to a fast native fs).
Config: `config/settings.yaml`,
`config/labeling.yaml`. Code: `src/nifty_gamma/`.
