# オッズ期待値しきい値研究 v1

- 研究専用ブランチ: `research/odds-value-threshold-20261225`
- 対象: 締切前に保存された `trifecta_latest.json`
- 結果照合: 同日 `trifecta_backtest_day.json`
- 入力: 各方式の `expected_return)、`observed_odds)、締切前の計算時刻
- 選択: `expected_return >= threshold` の出目を降順に並べ、重複出目を1件に統合
- 点数上限: 1／3／5点
- しきい値: 1.00、1.05、1.10、1.15、1.20、1.25
- 1点100円で回収率・的中率・純利益を計算
- `research_only=true`、`production_eligible=false`
- 本番予想、サイト表示、自動収集、購入判定は変更しない

初期再検証では、しきい値1.15・上限1点が2026/12/14〜12/21の保存済み範囲で回収率131.54%となった。ただし採用率は約28%であり、未採用レースを含む全レース分母と分けて表示する。追加期間の前向き検証が完了するまで本番採用しない。
