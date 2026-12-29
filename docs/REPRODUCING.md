# Reproducing the simulations

[English overview](../README.md) · [日本語の概要と実行手順](README.md) · [Release files](https://github.com/Riku-Tono/quantum-gravity-theory/releases/tag/v1.1.0)

Use a fresh extraction or a clean Git checkout. The Windows reference environment is 64-bit CPython 3.14.11, NumPy 2.5.5 and SciPy 1.18.1. The runner uses only the standard library until the numerical checks begin.

## Choose a run

Run these commands from the directory containing `reproduce.py`. Substitute `py -3.14` on Windows or `python3.14` on Unix if needed.

| Command | What it checks |
|---|---|
| `python -X utf8 -B reproduce.py --integrity-only` | SHA-256 of the distributed files, including both wheels in the offline edition |
| `python -X utf8 -B reproduce.py --setup` | Integrity, dependency setup and all nine test programs using the included tables |
| `python -X utf8 -B reproduce.py --setup --full` | Integrity, setup, clean rebuild of studies 1–8 and numerical replay of study 9 |

`--setup` requires pip with the `--python` option in the launching interpreter. It creates a dedicated environment in `.venv-repro` and installs the two pinned packages there. If you already have the dependencies in your active interpreter, omit `--setup`. The Windows x64 package supplies wheels for the regular CPython 3.14 build and uses `--no-index`. The small package needs access to a Python package index for setup and compatible binary wheels for the host platform.

The runner prints each step and elapsed seconds. A successful numerical check ends in `PASS`. For studies 1–8, full runs keep the generated data and individual program logs under a new `recomputed-*/study/` directory. Use `--out PATH` to select another **new** directory. The L² study generates about 250 MB of intermediate arrays. Leave at least 1 GB of free space for setup and outputs. Time depends on the CPU and other workloads.

The default `--jobs 2` runs two branches concurrently after the holdout study. Choose `--jobs 1` to serialize the branches or `--jobs 3` for more parallelism. The challenge and refinement scripts have their own three-worker pools. The runner limits OpenBLAS, MKL and OpenMP to one thread per library instance and runs each program in a separate Python process with assertions enabled.

## What is rebuilt?

For studies 1–8 the full run copies the Python sources and the [three numerical reference tables](../studies/reference/README.md) into a new tree. It never copies published results into that tree. The reference data supply a cross-check of the expected YY and XX values. They do not determine the environmental bound or any simulation parameter.

The runner launches the programs below from the staged study tree. Paths in the program column are relative to each module, and the reference archive path is relative to the tree root.

| Order | Study | Numerical programs in order | Tests |
|---|---|---|---:|
| 1 | [Environmental bound](../studies/environment_bound/) | `study.py --verify reference/yy_tables.zip` | 5 |
| 2 | [Exchange](../studies/path_exchange/) | `scan.py`, `shield.py` | 11 |
| 3 | [Inversion](../studies/sigma_zero/) | `run.py` | 7 |
| 4 | [Holdout](../studies/path_prediction/) | `freeze.py`, `validate.py`, `drift.py` | 6 |
| 5a | [L² residual](../studies/l2_calibration/) | `draws.py`, `analyze.py`, `refine.py` | 11 |
| 5b | [Drift](../studies/drift_study/) | `run.py all`, `challenge.py` | 11 |
| 5c | [Exchange checks](../studies/path_exchange/verify.py) → [Calibration](../studies/calibration_spec/) → [White noise](../studies/white_floor/) | Exchange `verify.py`, then `run.py` and `verify.py` in each subsequent study | 8 + 10 |
| 6 | [Model discrimination](../studies/kernel_test/) | `replay.py --full` in a separate workspace | 10 |

Quick mode runs all 79 tests on the distributed tables. Full mode runs the first 69 tests on the regenerated results, compares them to the snapshot and then invokes the ninth study. The [holdout lock](../studies/path_prediction/results/locked.json) includes the source hashes of four files. Its checksum detects accidental changes. It does not document independent preregistration. The Git attributes preserve the bytes of the snapshot on checkout.

### Study 9 replay

To run this part alone, use `python -X utf8 -B studies/kernel_test/replay.py --full` from the repository root with the pinned dependencies installed. It tests the snapshot, stages the inputs and reference results in a temporary directory, then performs these checks.

- Repeat the [six-model comparison](novelty/compare.py) and the near-distance simulations. Check the phase benchmarks and the six- and eight-distance separation calculations.
- Reuse the saved [near- and wide-range fitted coefficients](../studies/kernel_test/refit.md) to check the integrals and tables. To repeat that optimization from its starting points, run `python -X utf8 -B studies/kernel_test/refit.py` separately.
- Remove 16 output files from the temporary copy, regenerate them and rerun the ten tests. Check the selected count fields exactly across all 191 rows of five tables (`confirmation`, `drift`, `independent_mc`, `refitted_mc` and `adaptive`). The program prints the row counts and discards the temporary copy.

### Comparison rules for studies 1–8

- The expected set contains 73 CSV tables, 16 JSON files and the holdout checksum. The runner reports the number of byte-identical outputs. When bytes differ, it compares CSV rows in order and JSON objects by key, using relative tolerance 10⁻⁹ and absolute tolerance 10⁻¹² for floating-point data. Counts, settings and categorical fields should remain stable.
- The drift summary reports runtime versions separately. The holdout hash in each run is checked against that run's own lock file. The lock's numerical contents are compared across runs.
- The reference-table check recomputes 86,444 values with an absolute tolerance of 10⁻¹². The original study PDF names the source archive. The release contains only its required numerical columns.
- Seeds and trial counts are fixed in the code. Different hardware, library versions or floating-point implementations can move a threshold or alter random draws. Inspect any reported difference before interpreting results. A passed check applies to the implemented simulation and assumptions.

### Check a download

Use the published [SHA256SUMS.txt](https://github.com/Riku-Tono/quantum-gravity-theory/releases/download/v1.1.0/SHA256SUMS.txt) to compare the ZIP hash before extracting. PowerShell users can run `Get-FileHash -Algorithm SHA256 .\quantum-gravity-theory-v1.1.0*.zip`. The internal `SHA256SUMS` covers the extracted files. Editing them or rerunning a module in place can change those hashes. Use a separate working copy for exploratory edits.

## Optional figures and reports

The numerical runner does not render PNG or PDF files. The release includes the finished figures and six Japanese reports. Run the following separately from a working copy because they replace their output files.

- [README chart](figures/zero_shift.py) — `python -X utf8 -B docs/figures/zero_shift.py` with Matplotlib. The chart uses the nominal curves and the finite-sphere roots, independent of the single holdout example.
- [Exchange](../studies/path_exchange/figures.py), [calibration](../studies/calibration_spec/figures.py) and [white-noise](../studies/white_floor/figures.py) plots — run the corresponding `figures.py` with Matplotlib and a Japanese font. The saved study plots use Matplotlib 3.10.9.
- [Japanese reports](pdf/) — the first five use the matching `report.py` scripts. The reference setup for these reports uses Windows, Meiryo, Python 3.13 and ReportLab 5.2.0. The [sixth report](../studies/kernel_test/report_ja.py) uses ReportLab and Windows Yu Gothic. Its output is `output/pdf/kernel_test_ja.pdf`. The distributed copy is in `docs/pdf/`.

## 日本語での補足

- ファイルだけの確認は `python -X utf8 -B reproduce.py --integrity-only`。展開前の ZIP はリリースの SHA256SUMS.txt、展開後のファイルは同梱の SHA256SUMS で照合する。
- `--setup` は専用環境に数値計算用の 2 パッケージを導入する。すでに同じ版が入った Python を使用する場合は省略できる。オフライン版は通常の Windows x64 版 CPython 3.14 用。
- `--full` は解析 1〜8 を元の結果表を持ち込まず、別のフォルダで乱数生成から再計算する。新しい出力先は `--out`、並行数は `--jobs 1`〜`3` で指定できる。90 ファイルを照合した後、解析 9 を別の一時フォルダで再計算する。
- 解析 9 では一部の適合係数を保存値から読み込んで再検算する。主要 5 表・191 行で指定した計数を照合し、一時フォルダは終了時に削除する。[単独での再現手順](../studies/kernel_test/README.md)も参照。
- 数値の比較では、浮動小数点値の相対許容差を 10⁻⁹、絶対許容差を 10⁻¹² とした。モンテカルロの結果が環境差で変わった場合は差の出た表を確認する。計算の一致は実機での検証を意味しない。
- 図と PDF は同梱済みで、数値の再計算とは別に作成する。個別のプログラムを直接実行すると元の結果を上書きすることがあるため、再現にはルートの `reproduce.py` を使う。
