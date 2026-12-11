「次」「予想して」「更新」の現行本番表示は [次レース表示](next-race-display.md) を参照。以下は旧版。

# Saved forecast display v3.1.0 (固定表示定義)

Updated: 2026-12-10 JST. This is the canonical presentation-only contract for Japanese ChatGPT commands 「予想して」「次のレース」「次のレース予想」「更新」「更新して」 and the update follow-up. Read at the start of a new chat and when the display version changes. This supersedes the default layout in v2.0.0. Previous versions remain in Git history. Do not change forecasting, collection, settlement, or training code to render this view.

## 1. Scope and saved sources

- Use current JST date/time. Select the next three scheduled races with official cutoff strictly later than now and no posted result, sorted by cutoff, venue code, race number. If fewer exist, show fewer. Recheck cutoff if retrieval takes long; do not label a closed race as open. Pin source branch SHAs per read session where possible; report if not pinned.
- Schedule: `boatrace-live:live/YYYY-MM-DD/schedule.json`.
- Mandatory five rows, in this order:
  1. 従来型: `boatrace-live:live/YYYY-MM-DD/trifecta_latest.json`, methods.previous
  2. 現行型: same file, methods.current
  3. オッズなし従来: `boatrace-live:live/YYYY-MM-DD/odds_free_trifecta_latest.json`, methods.previous
  4. オッズなし現行: same file, methods.current
  5. 展示14型: `boatrace-live:live/YYYY-MM-DD/exhibition14_dual_latest.json`
- Independent research: `research-independent-live:YYYY-MM-DD/latest.json` (A,B,C,D,E,F,G,H,K,N,O4,Q,T1,T2,T3,U,V and any newly saved comparable research methods). X20: same branch `YYYY-MM-DD/x20_latest.json`, and immutable `YYYY-MM-DD/x20_predictions/{race-key}/{HHMM}/X20_60d_venue_frozen.json`.
- Validate date, race key, cutoff revision, saved status where present, calculation timestamp at or before now and strictly before cutoff. Never reconstruct missing original predictions; never substitute another policy under the same name. Preserve ordered trifecta digits (124 and 142 differ). Use independent saved trio if it differs from the unordered trifecta digits; explicitly label both in that case. Do not silently reinterpret predictions.
- Missing forecast: 未算出. Missing source/metric/odds: 未取得. Transport failure: 取得エラー. Always retain the five mandatory rows even if their forecast is missing. No false zero rates for an empty or unavailable cohort.

## 2. Today's venue-specific evaluation

- Scope: today's settled races at the same venue, available by the observation time. Show the sample size for each policy (or state the sample sizes when common). Keep provisional or history-limited research explicitly marked; do not imply out-of-sample profitability.
- Legacy trifecta: `boatrace-live:live/YYYY-MM-DD/trifecta_backtest_day.json` (mode previous/current). Odds-free: `odds_free_trifecta_backtest_day.json` (mode previous/current). Display saved policy-specific hit and revenue. Trio: use native saved trio scores if available, otherwise compare the unordered three digits of the saved prediction against official saved trio settlement in `results/{race-key}.json`; use that payout, not trifecta payout. Report missing results and the actual evaluated denominator; do not invent or count missing results as losses.
- Exhibition14: `exhibition14_dual_backtest_day.json` with separate trifecta_hit, trifecta_paid, trio_hit, trio_paid.
- Independent research: `research-independent-live:YYYY-MM-DD/score.json`, group by full model identity and venue; separate trifecta_hit/paid and trio_hit/paid. Keep history_status and validation limitations. Use only settled pre-cutoff forecasts, not retrospective regenerated predictions, unless explicitly requested and separately labeled.
- Each market: hit rate = 100 * hits / evaluated bets; ROI = 100 * total payout including verified refunds / total stake. One 100-yen single combination per eligible race unless saved policy explicitly specifies otherwise; disclose differing stake/count or refund handling. Refund is not a hit. Do not confuse six-permutation drill-down with the one-combination evaluation. Use exact unrounded metrics for comparisons and eligibility; format percentages to one decimal where needed. Put bold ★ immediately before every ROI >= 100% (including exactly 100%), never on hit rates. Missing denominators are not zero.
- Mandatory five models always displayed separately, even with identical forecasts or metrics.
- Research filter: independently for trifecta and trio, consider saved, valid research predictions with comparable same-venue same-day scores and ROI >= 100% in that market. Among eligible models retain those with the highest hit rate in that market, including ties. Display the union of the two selections, without duplicating a model. Show both markets' metrics even if the other market has ROI below 100%. This operationalizes 「回収率100%以上かつ的中率上位」 without an arbitrary numerical hit-rate threshold. If no eligible model exists, say 研究上位方式：該当なし; if eligible models lack saved predictions or metrics, state the missing status without inventing a prediction. Do not exclude mandatory five by this filter.
- For compactness only group research rows if prediction(s), both hit rates, both ROI values, denominators and relevant history/validation status are identical. Keep all grouped model names. X20 exclusion panel remains independent of the research row filter; X20's forecast row is included only if it qualifies on verified comparable scores.

- For every displayed method, list today's winning race numbers at that same venue separately for trifecta and trio (3単的中R / 3複的中R). Use exactly the same settled, time-valid, policy-specific cohort used for that method's displayed market hit rate and ROI. Derive the list only from saved hit flags or the verified saved trio settlement comparison defined above; exclude refunds, cancellations, unresolved and missing results. Sort ascending, deduplicate race keys, format e.g. 2R・5R. Use なし only for a nonempty evaluated cohort with zero hits; 未取得 for unavailable or unverified hit lists. The number of listed race numbers must equal the numerator of the corresponding hit rate. Group research rows only when both hit-race lists, as well as all existing grouping criteria, match. Never infer winning races from aggregate hit counts. This is a display-only aggregation, not new forecasting.

## 3. Default display (Japanese; repeat per race)

Header: 次の3レース予測; date/time of saved data read; ★＝本日の会場別回収率100%以上. Order races by cutoff.

### 会場・R　締切HH:MM

| 方式 | 予測 | 3単的中率 | 3単回収率 | 3単的中R | 3複的中率 | 3複回収率 | 3複的中R |
|---|---|---:|---:|---|---:|---:|---|
| 従来型 | 未算出 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 |
| 現行型 | 未算出 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 |
| オッズなし従来 | 未算出 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 |
| オッズなし現行 | 未算出 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 |
| 展示14型 | 未算出 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 |
| 研究上位方式（該当時） | 未算出 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 |

Example layout only, not current data. Actual saved predictions appear as clickable three-digit ordered combinations. Each link is a ChatGPT follow-up query, e.g. value "132", query "YYYY-MM-DDの会場7Rの132の三連単全6通りを最新保存オッズ・人気順位付きで表示して。人気順位は数字のみ、20位以内は太字。". If the UI lacks a follow-up control, display copyable text and state the limitation; do not fabricate URLs.

| 項目 | 艇番 | 確率 |
|---|---:|---:|
| 除外① | 未算出 | ― |
| 除外② | 未算出 | ― |
| 同時除外 | 未算出 | ― |
| 固定2艇 | 未算出 | ― |

- Use X20's saved exclusion24 and highest-ranked saved fixed pair. 除外①/② are the two highest marginal probabilities of not appearing in the top three (not conditional); 同時除外 is the probability neither appears. 固定2艇 probability is the probability both appear among the top three. Percentages generally one decimal; preserve exact internal values.
- If exclusion24/fixed pairs are absent but the valid immutable saved full 120 legal ordered probabilities are present, aggregate those probabilities for display only: finite, nonnegative, sum approximately 1; rank exclusions descending, ties by lane; rank the six possible unordered pairs among the remaining four lanes by joint inclusion descending, ties numeric. No new model inference. If the saved probabilities are unavailable, show 未算出 or the actual error.
- 組み合わせ: all four unordered three-lane combinations of the four non-excluded lanes, sorted ascending. Each is an independent clickable follow-up for all six ordered permutations with saved odds and popularity. Example (not a forecast): 123 / 124 / 134 / 234. If exclusions unavailable, combinations = 未算出. Optional explicit whole-cell request for all 24 permutations remains supported.
- Show sample counts and limitations; separate races by a divider. No unrequested monthly trend columns.

## 4. Odds drill-down

For a single prediction or triple, show all six legal ordered permutations, including the selected ordered prediction, no duplicates. Use the latest verified saved odds snapshot for the same date, venue and race, observed at or before now and before cutoff for a pre-race view; distinguish current from final odds. Source candidates include `boatrace-live:live/YYYY-MM-DD/timed/{race-key}/{HHMM}-{slot}.json` (pages.odds3t), and validated current_odds_reference/history snapshots. Do not fetch new odds just to render.

Display race/cutoff, odds observation and publisher time when available, then table 三連単 | オッズ | 人気順位. Sort ascending popularity by default, ties numeric ordered combination; show all six even if odds missing. Popularity is numeric only when known, bold for ranks 1–20. Use saved rank or compute competition rank (1 + number of strictly lower odds) only from a complete valid saved 120-odds snapshot; disclose ranking basis. Unknown odds/rank = 未取得. For an explicit four-triple request, show all 24 permutations with the same rules.

## 5. Update follow-up and invariants

End the next-three-race display with clickable 「🔄 次の3レースに更新」 carrying the full command:

最新保存データから次の3レースを表示。従来型・現行型・オッズなし従来型・オッズなし現行型・展示14型は必ず表示。研究方式は回収率100%以上かつ的中率上位のみ表示。予測番号リンク・三連単三連複の的中率と回収率・各方式の本日同会場の3単的中Rと3複的中R・100%以上は★・除外①②・同時除外・固定2艇・全4パターンの組み合わせリンクを表示。再予測は禁止。

- Read-only render: no fresh forecasting, purchases, collection launches, writes to prediction files, model changes or unnecessary bulk reads. No TinyFish or additional paid sources. Research results and short daily ROI do not guarantee future returns.
- Results/backtest only on explicit request. Keep trio and trifecta distinct, bold winning combination and matching prediction for the relevant market, report actual payouts, stakes, return and ROI as requested. No outcome leakage.
- Explicit alternative-view requests remain supported: all-model view, verified quant, legacy market, entry-only and historical X20 settlement views. Use policy-specific saved data; never substitute one policy's scores for another. The previous v2.0.0 and v1 resolver notes are preserved in Git history; the v3.1 default takes precedence over those layouts.
- Update this single document and increment version when the user changes the display definition. GitHub stores the specification; ChatGPT or other clients must read and apply it. Registration alone does not automatically synchronize ChatGPT chats, modify existing automations, or implement a new renderer.
