# Diósi–Penrose モデルで経路相関の符号反転を予測する

[![DOI・全バージョン共通](https://zenodo.org/badge/DOI/10.5281/zenodo.25768249.svg)](https://doi.org/10.5281/zenodo.25768249)

[English](../README.md) · **日本語** · [解析一覧](../studies/README.md) · [再現用 ZIP](https://github.com/Riku-Tono/quantum-gravity-theory/releases/download/v1.1.1/quantum-gravity-theory-v1.1.1.zip) · [Windows x64 オフライン版](https://github.com/Riku-Tono/quantum-gravity-theory/releases/download/v1.1.1/quantum-gravity-theory-v1.1.1-win-x64-py314.zip) · [SHA-256](https://github.com/Riku-Tono/quantum-gravity-theory/releases/download/v1.1.1/SHA256SUMS.txt) · [引用情報](../CITATION.cff)

**ある経路間隔での測定から、間隔を変えたときに相関の符号が反転する位置を予測できるか。** 模擬実験では、経路間隔を 5.5 μm から 7.75 μm に広げると、反転点は **+0.202215 μm** 移動した。ただし、移動を検出できても、2 粒子に共通する力があると Diósi–Penrose（DP）モデルの正則化幅 σ を誤って推定することがある。

> 全結果はシミュレーションによる。実機での独立校正データはなく、重力に由来する相関を実験で検出したとは言えない。

![補正相関の零点は A で 19.577728 μm、B で 19.779943 μm](figures/zero_shift.png)

[曲線のデータ](../studies/path_prediction/results/curves.csv) · [零点の計算表](../studies/sigma_zero/results/geometry.csv) · [作図コード](figures/zero_shift.py)

## 再現手順

どちらかの ZIP を展開し、`reproduce.py` のあるフォルダで実行する。**CPython 3.14 と pip** が必要。Windows では `python` を `py -3.14` に置き換えられる。

```sh
python -X utf8 -B reproduce.py --setup
```

ファイルのハッシュを照合し、専用の仮想環境 `.venv-repro` に [NumPy と SciPy](../requirements.txt) を導入する。続いて同梱の結果を使って **9 解析・79 件のテスト**を実行する。通常版は初回に依存パッケージをダウンロードする。オフライン版には Windows x64 用の標準 CPython 3.14 向けパッケージを同梱した。Python 本体は別途必要。

**数値を再計算する**場合は以下のコマンドを使う。解析 1〜8 は保存済みの結果表をコピーせず、乱数による模擬実験からやり直す。解析 9 は主要な模擬実験を再実行し、一部の適合結果は保存した係数を使って検算する。空き容量は 1 GB 以上を見込んでおく。

```sh
python -X utf8 -B reproduce.py --setup --full
```

解析 1〜8 の結果と実行ログは `recomputed-*/study/` に出力される。解析 9 は別の一時フォルダで実行し、照合結果を画面に表示する。元のデータは保たれる。[再現手順の詳細](REPRODUCING.md)に照合の許容差、実行環境、図や PDF の再作成方法をまとめた。

## どの相関の符号が反転するのか

質量 10⁻¹⁴ kg の球を 2 個置き、それぞれの球が通る 2 経路の間隔を **L**、各球の経路の中点どうしの距離を **D** とする。2 組の経路を粒子間の軸に沿って直列に配置し、σ = 10 μm、保持時間 5 秒とした。球の有限半径と 64 回の経路交換を計算に入れた。経路を量子ビットとして測る相関 XX・YY と、独立に推定した環境位相の雑音から、補正相関 **Z** を求める。

冒頭の図は理想的に補正した Z の期待値を示す。L = 5.5 μm のとき、[環境を含む補正前の YY](../studies/sigma_zero/results/summary.json) は D = 15〜30 μm の走査で 16.678 μm と 19.849 μm の **2 か所**でゼロになる。どちらをそのまま使っても σ の推定は偏る。

| 配置 | 経路間隔 L | 測定する距離 D | Z の理論上の零点 |
|---|---:|---:|---:|
| A・σ を推定 | 5.50 μm | 18.50、21.00 μm | 19.577728 μm |
| B・予測を検証 | 7.75 μm | 18.75、21.00 μm | 19.779943 μm |

[A からの予測を固定](../studies/path_prediction/results/locked.json)してから B の計数を独立に生成した。両者に使った物理モデルは同じ。[本測定 600 万回の例](../studies/path_prediction/results/validation.json)では、A から予測した B の反転点は 19.780294 μm、σ を再調整せず B のデータから読み取った値は 19.775446 μm だった。[10 万反復の集計](../studies/path_prediction/results/power.csv)では、読み取り値と予測値の差の中央 95% は −0.124〜+0.121 μm となった。

**移動なしの対照**には、B の固有曲線を水平にずらし、零点を A に合わせたモデルを使う。これを棄却しても、零点を動かす別の環境雑音は排除できない。

## 別のモデルでも同じ判定を通るか

[各モデルを 10 万回ずつ模擬](novelty/comparison.json)すると、符号・零点移動・B での予測との整合という 3 条件を通った割合は、DP が **87.966%**、DP に似せた 3 成分のガウス雑音が **87.713%** だった。零点が予測どおりに移動しても、相関の起源は一つに絞れない。

[解析 9](../studies/kernel_test/README.md) では、全距離で共通の非負のガウス成分を最大 3 個まで許し、6 距離の YY と最遠点 127 μm の XX を組み合わせた。σ = 10 μm で対称な環境が既知と仮定し、DP に従う独立な 3,200 万ショットを 1 組として、[10 万組のうち 95,802 組](../studies/kernel_test/results/width_bound.json) でこの 3 成分モデル群を棄却した。

誤棄却率の上限 5% は、[数値的に求めた分離幅](../studies/kernel_test/width_bound.md)が成り立つことを条件とする。区間演算による厳密な証明は行っていない。さらに、同じ結合条件で[連続混合](novelty/methods.md)を許すと DP の空間核を厳密に再現できる。[先行研究との比較](novelty/README.md)と[図解 PDF](pdf/kernel_test_ja.pdf)に詳しい条件をまとめた。

## 移動が見えても σ の推定は偏り得る

本測定 700 万回を 100 周期に分け、各測定ブロックの前後で校正した。ここに L² に比例する未補正の相関率を加えると、移動の検出力を保ったまま σ の推定精度が低下した。表は σ = 10 μm での模擬実験の集計値。

| A 換算の追加相関率 | 模擬反復 | 誤検出率 | 移動の検出力 | σ が ±1% 以内 |
|---|---:|---:|---:|---:|
| [なし](../studies/drift_study/results/confirm.csv) | 120,000 | 3.65% | 91.99% | 120,000 / 120,000 |
| [+0.00075 s⁻¹](../studies/drift_study/results/challenge.csv) | 36,000 | 3.29% | 93.03% | 73.93% |

そこで、DP 信号を拾わず L² 型の環境成分だけを取り出せる独立な補助センサーを仮定した。**この分離能力は実機では未確認**である。真の σ を 9.9、10.0、10.1 μm、A 換算の相関率を −0.00075、0、+0.00075 s⁻¹ とした 9 条件で、通常の校正 30 万窓に以下の 5 秒窓を追加した。

| 追加窓数 | 誤検出率の上限 | 検出力の下限 | σ が ±1% 以内の割合の下限 | 残差が目標内の割合の下限 | 想定日数 |
|---:|---:|---:|---:|---:|---:|
| 1,800 | 4.721% | 90.361% | 96.030% | 58.37% | 423.53 |
| 30,000 | 4.730% | 90.390% | 99.991% | 96.03% | 425.16 |

[最初の 3 指標](../studies/l2_calibration/results/summary.json)と[残差の範囲内率](../studies/l2_calibration/results/coverage.csv)は別々に多重比較を補正した。残差の目標は A 換算で **−0.00015〜+0.00053 s⁻¹**。各限界は模擬反復の統計誤差を評価したもの。窓数の厳密な最小値、計算した点の間の性能、装置での達成可能性はいずれも未確定である。

[雑音源別の計算](../studies/white_floor/results/sensitivity.csv)では、各粒子に独立に働く雑音が両測定点の相関を同率で弱めると、統計精度は落ちても、期待値の比を取る際に減衰分が相殺される。一方、周囲 8 K での熱光子散乱による相関を校正から外すと、A での σ の推定値が **+0.109 μm** 偏った。

## 9 つの解析と資料

初めの 2 件では経路を粒子間の軸に直交させる。符号反転を扱う 3 件目以降は直列配置を用いる。

| 調べたこと | 解説とコード | 結果 |
|---|---|---|
| 相関したガウス位相雑音だけで作れる YY の上限 | [環境上限](../studies/environment_bound/README.md) | [要約](../studies/environment_bound/results/summary.json)・[PDF](pdf/environment_bound_ja.pdf) |
| 低周波振動を抑えられる経路交換の条件 | [経路交換](../studies/path_exchange/README.md) | [候補表](../studies/path_exchange/results/candidates.csv) |
| 有限半径の球で反転点から σ を逆算する方法 | [正則化幅の推定](../studies/sigma_zero/README.md) | [配置表](../studies/sigma_zero/results/geometry.csv)・[PDF](pdf/sigma_zero_ja.pdf) |
| 経路間隔を変えても予測が成り立つか | [予測と検証](../studies/path_prediction/README.md) | [検出力](../studies/path_prediction/results/power.csv)・[PDF](pdf/path_prediction_ja.pdf) |
| 推定を左右する校正誤差 | [装置条件](../studies/calibration_spec/README.md) | [許容幅](../studies/calibration_spec/results/tolerances.csv) |
| 装置が時間変化したときの校正タイミング | [ドリフト](../studies/drift_study/README.md) | [外乱への感度](../studies/drift_study/results/challenge.csv)・[PDF](pdf/drift_study_ja.pdf) |
| 追加の校正窓数と残差の関係 | [L² 型相関の校正](../studies/l2_calibration/README.md) | [格子点の検算](../studies/l2_calibration/results/grid_check.csv)・[PDF](pdf/l2_calibration_ja.pdf) |
| どの白色雑音が σ を偏らせるか | [白色雑音の起源](../studies/white_floor/README.md) | [感度](../studies/white_floor/results/sensitivity.csv) |
| どのガウス混合が DP と同じ相関を作れるか | [モデルの識別](../studies/kernel_test/README.md) | [6 距離の結果](../studies/kernel_test/results/width_bound.json)・[PDF](pdf/kernel_test_ja.pdf) |

別の横配置による[基準計算](../studies/environment_bound/results/summary.json)では、5 秒、D = L = 10 μm で DP と環境を合わせた予測は YY = 0.293957 だった。対称ガウス位相雑音で、環境相関率の上限を独立に 0.030 s⁻¹ と保証できれば、環境だけで作れる YY は最大 0.225594 となる。上限を約 0.04432612 s⁻¹ まで緩めると同じ平均値を環境だけで再現できる。上限値は設計上の仮定である。[元の計算との照合](../studies/reference/README.md)には数値表だけを使用した。

## ライセンス

Copyright © 2026 Riku Tono.

- **コード**　独自に作成した Python コード、テスト、再現スクリプトには [MIT ライセンス](../LICENSE)を適用する。複製物やソフトウェアの重要な部分には著作権表示と許諾文を残す。
- **資料とデータ**　独自に作成した解説、レポート、図、数値表には、著作権等の権利が及ぶ範囲で [CC BY 4.0](../LICENSES/CC-BY-4.0.txt) を適用する。共有時は Riku Tono を著者として示し、[元のリリース](https://github.com/Riku-Tono/quantum-gravity-theory/releases/tag/v1.1.1)と[ライセンス](https://creativecommons.org/licenses/by/4.0/)へのリンクを添え、変更した場合はその旨を明記する。

オフライン版に同梱した NumPy・SciPy など、第三者の著作物にはそれぞれのライセンスが適用される。

## 引用情報

Riku Tono (2026). *Predicting a sign change in Diósi–Penrose path correlations* (version 1.1.1) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25768250](https://doi.org/10.5281/zenodo.25768250) · [GitHub リリース](https://github.com/Riku-Tono/quantum-gravity-theory/releases/tag/v1.1.1) · [CITATION.cff](../CITATION.cff)
