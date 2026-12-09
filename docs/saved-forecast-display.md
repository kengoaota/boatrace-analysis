# Saved forecast display v2.0.0 (固定表示定義)

Updated: 2026-12-10 JST. This file is the single canonical **presentation** contract for the Japanese ChatGPT command 「予想して」「次のレース」「次のレース予想」「更新して」. Read this file at the start of a new chat or whenever the display version changes. Do not alter the model, collect new data, or regenerate a forecast just to render this view. This contract does not itself change a user's ChatGPT settings or automatically bind other chats to GitHub.

## 1. Data and chronology

- JST current date/time; select exactly the next 3 scheduled races with official cutoff later than now, ascending cutoff, then venue code and race number. If fewer exist show all; never invent future races. Pin each source branch SHA for a single read session.
- Schedule: `boatrace-live:live/YYYY-MM-DD/schedule.json`. Original forecasts: `research-independent-live:YYYY-MM-DD/latest.json` (17 saved independent methods A,B,C,D,E,F,G,H,K,N,O4,Q,T1,T2,T3,U,V); X20: same branch `YYYY-MM-DD/x20_latest.json` and immutable `YYYY-MM-DD/x20_predictions/{race-key}/{HHMM}/X20_60d_venue_frozen.json`. Validate date, race key, cutoff, status saved, timestamps before cutoff and at or before now. Never reconstruct a missing original forecast.
- Original forecasts include X20's saved trifecta (18 methods total); deduplicate identical **ordered** combinations only (124 and 142 are different). Render in canonical method order, X20 last, no model labels in this cell. Retain missing method counts/reasons separately when needed. Do not substitute legacy or odds-free models for these 18 methods unless explicitly requested.
- X20 display is an aggregation of immutable saved probabilities, not new inference. Use saved exclusion24/fixed pairs when valid; otherwise derive the presentation from the saved full 120 legal ordered probabilities, lexicographic permutations of 1..6, distinct lanes; finite nonnegative, sum approximately 1. First and second exclusions are the two highest marginal probabilities of NOT appearing in top three (not conditional). Sort descending, ties by lane number. Check first lane/probability against saved X20 outside_top3. Fixed pairs: among remaining 4 lanes rank all 6 unordered pairs by sum of saved probabilities containing both lanes, descending, ties numeric. Four triples: all 4 unordered combinations of remaining lanes, ascending. Never invent probabilities from another model or result.
- Venue metrics: X20 two-exclusion historical settlement report, with explicit period, source and cohort. Use `research-x20-results:YYYY-MM-DD/x20_settlement.json` for explicitly requested daily metrics (`exclusion24_venue`), or the latest verified historical research report for the requested period. Never mix retrospective reconstruction with saved predeadline scores without marking it. Show validation count, both-exclusion success rate, trifecta ROI, trio ROI. No unrequested monthly trend columns. Report excluded/missing cases separately. Do not choose a different historical period silently.
- When displaying odds drill-down: use latest saved odds snapshot for that race and cutoff at or before now; never use future/confirmed odds for an open race. Print snapshot time. If the stored odds/rank are missing show 未取得 (rank must be sourced, or determined from a complete saved 120-odds snapshot, with ties and source noted). No external collection or recalculation of forecasts.
- Missing forecast or X20: 未算出. Missing data/odds: 未取得. Retrieval error: 取得エラー. Never silently convert a retrieval failure into 未算出. Do not display an empty cell for missing values. Mark coverage-limited and research-only outputs as such.

## 2. Default three horizontal tables (Japanese, mandatory order)

### Table 1: Next three races

| 会場・締切 | 元予想 | 除外① | 除外② | 固定2艇候補 |
|---|---|---|---|---|
| 丸亀10R 19:36 | 124・123・142 | ⑥ 88.13% | ⑤ 58.15% | 12・14・13・24・23・34 |

Example row only (2026-12-09), not current prediction. Original forecasts in compact ordered three-digit form; exclusions use circled lane and percent to two decimals; fixed pairs are all six pairs ranked as above.

### Table 2: Venue metrics

| 会場 | 検証数 | 的中率 | 三連単回収率 | 三連複回収率 |
|---|---:|---:|---:|---:|
| 丸亀 | 未取得 | 未取得 | 未取得 | 未取得 |

State period/cohort and report source immediately near this table; percentage = 100 * payout / stake, including verified refunds in payout.

### Table 3: Four remaining triples

| 会場 | 全4パターン |
|---|---|
| 丸亀10R | 123・124・134・234 |

The entire four-pattern cell is one clickable follow-up (not a link to a fabricated URL). On a client with follow-up capability, use value "123・124・134・234" and query "丸亀10Rの123・124・134・234の三連単全24通りを最新保存オッズ・人気順位付きで表示して。人気順位は数字のみ、20位以内は太字。". Substitute the actual date/race/patterns on each row. When follow-up controls are unavailable, display copyable text and explicitly note the UI limitation. Do not replace it with an unrelated web link.

## 3. Drill-down on a four-pattern cell

Expand exactly all six permutations of each of the four triples, no duplicates (24 total), with two groups of columns side-by-side. Sort each group lexicographically by ordered digits unless the user requests another order. Use the latest saved snapshot, display the observation timestamp, and keep odds and popularity together. Popularity column is digits only when known, bold for ranks 1–20; unknown is 未取得. No other highlighting or fabricated odds.

| 出目 | オッズ | 人気 | 出目 | オッズ | 人気 |
|---|---:|---:|---|---:|---:|
| 123 | 未取得 | 未取得 | 134 | 未取得 | 未取得 |

Example layout only. Render all 24 rows as 12 lines (two combinations per line). If exclusions are unavailable the four-pattern follow-up is 未算出; never generate a pattern from an unsaved forecast.

## 4. Separate views and invariants

- Results/backtest: only when requested. Place actual ordered winning combination next to race/venue in bold; bold matching prediction according to the market, show actual trifecta payout odds and investment, return, ROI, and profit as requested. Keep trifecta and trio separate. Do not use postrace results for pre-race prediction.
- Read-only; no purchases, no workflow launches, no writes to forecasts, no fresh model inference. No TinyFish, additional paid sources, bulk raw history in chat, or unnecessary repeated reads. Research-only forecasts must not be represented as verified profitable forecasts. No guaranteed returns.
- This version supersedes v1 for default next-three-race presentation. Legacy market, quant, and explicit alternative-view requests retain the existing resolver and policy-specific validation below. Do not change the saved forecast computation to satisfy a presentation change.
- Update this single document when the user explicitly changes format; increment the version and preserve Git history. Other clients should fetch the canonical document when needed. ChatGPT-specific clickable controls are rendered by ChatGPT, not GitHub.

## Appendix: previous v1 contract and legacy resolver

For ChatGPT and other read-only clients: pin today's source branch commits, fetch only the saved schedule and the six latest forecast files, and run scripts/resolve_saved_forecasts.mjs (export resolveSavedForecasts(input, nowISO)). Input keys: schedule, prediction, exact, flex, quant, entry, research. Source paths: boatrace-live live/YYYY-MM-DD/{schedule,predictions_latest,trifecta_latest,flexible_market_trifecta_latest}.json; quant-fixed-verified-live, entry-only-verified-live, research-independent-live each YYYY-MM-DD/latest.json. All docs must match date and cutoff revision. Select the next three open races and newest saved market reference across exact8 and flexible snapshots. Odds-free native forecasts are separate rows; never substitute a different policy under the same name. Verified quant and independent research remain separate. Show calculation timestamp and source, mark stale history/reference-only; null must show the reason (pending/source unavailable), not a blank. Transport errors must be reported, not relabeled as uncalculated. No computation of new forecasts, purchases, collection, modification of original data, or workflow launch. Existing scoring stays policy-specific: exact8 returns do not validate flexible or odds-free outputs. New models require separate validation.

