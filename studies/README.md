# Study index · 解析一覧

[English overview](../README.md) · [日本語の概要](../docs/README.md) · [Reproduction guide / 再現手順](../docs/REPRODUCING.md)

各フォルダの README に解析条件と実行例、`results/` に数値表があります。符号反転の予測を追うには **03 → 04**、校正誤差が気になる場合は **05 → 07** の順に読めます。

| | Study | 解析テーマ | Data |
|---|---|---|---|
| 01 | [Environmental bound](environment_bound/README.md) | 環境だけで作れる相関の上限 | [YY](environment_bound/results/summary.json) |
| 02 | [Path exchange](path_exchange/README.md) | 低周波振動と経路交換 | [候補表](path_exchange/results/candidates.csv) |
| 03 | [Inversion](sigma_zero/README.md) | 符号反転から正則化幅 σ を推定 | [反転距離](sigma_zero/results/geometry.csv) |
| 04 | [Holdout prediction](path_prediction/README.md) | 間隔を変えたときの予測と検証 | [検出力](path_prediction/results/power.csv) |
| 05 | [Calibration requirements](calibration_spec/README.md) | 雑音源ごとの校正条件 | [許容幅](calibration_spec/results/tolerances.csv) |
| 06 | [Instrument drift](drift_study/README.md) | 時間変化と交互測定 | [外乱への感度](drift_study/results/challenge.csv) |
| 07 | [Independent calibration](l2_calibration/README.md) | L² 型相関の残差と校正窓数 | [範囲内率](l2_calibration/results/coverage.csv) |
| 08 | [White noise](white_floor/README.md) | 白色雑音の物理起源と σ の偏り | [感度](white_floor/results/sensitivity.csv) |
| 09 | [Model discrimination](kernel_test/README.md) | DP とガウス混合を見分ける距離と測定条件 | [6 距離の結果](kernel_test/results/width_bound.json) |

[Prior work and alternative models / 先行研究と代替モデル](../docs/novelty/README.md) · [Reference data / 照合用数値表](reference/README.md) · [Japanese reports / 日本語 PDF](../docs/pdf/)

Run `python -X utf8 -B reproduce.py --setup` from the [repository root](../) to check all nine studies. The calculations use simulated data throughout.
