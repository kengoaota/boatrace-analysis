# Feature-separated five-way and variable third-place policy (research only)

Date: 2026-12-25

## Five independent candidate generators

Each generator must rank the complete valid 3T/2T candidate universe independently. No generator may receive another generator's top-five list.

1. **market_value**: calibrated probability × pre-cutoff odds; probability weight 0.80, value weight 0.20.
2. **exhibition**: exhibition time/rank, start timing, motor/hull exhibition signals.
3. **racer_rank**: class, recent finish history, local history, course-specific history.
4. **venue_flow**: venue lane prior, wind/wave, entry/order changes, likely winning pattern.
5. **upset**: non-1st favorite, reverse order, outside-lane and upset indicators; probability gate required.

Each method saves its own full ranking, method inputs, score version, and missing-feature flags. The five-way display is a union of saved rankings, not a re-ranking of a common source list.

## Third-place candidate cap

The cap is applied after the independent third-place probability ranking.

| First candidate's pre-cutoff trifecta odds | Maximum third-place candidates |
| --- | ---: |
| 1–10x | 1 |
| >10–30x | 2 |
| >30–80x | 3 |
| >80x | 4 |

The cap is not a requirement to fill all slots. Reduce the count when:

- the probability gap to the next candidate is below the calibrated margin;
- expected return is below the research threshold;
- the candidate conflicts with the selected first/second boats;
- the required odds snapshot or feature set is incomplete.

## Evaluation contract

- Training: 2026-12-01–2026-12-21.
- Untouched holdout: 2026-12-22–2026-12-25.
- Primary metrics: race hit rate and ROI.
- Also report total bets, all-race coverage, venue/day stability, and ROI after removing top 1/3/5 payouts.
- Never fill missing third-place candidates from another method.
- No production adoption until the same policy repeats on a new forward block.
