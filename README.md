# Predicting a sign change in Diósi–Penrose path correlations

[![DOI · all versions](https://zenodo.org/badge/DOI/10.5281/zenodo.25768249.svg)](https://doi.org/10.5281/zenodo.25768249)

**English** · [日本語](docs/README.md) · [Study index](studies/README.md) · [Reproduction ZIP](https://github.com/Riku-Tono/quantum-gravity-theory/releases/download/v1.1.1/quantum-gravity-theory-v1.1.1.zip) · [Windows x64 offline ZIP](https://github.com/Riku-Tono/quantum-gravity-theory/releases/download/v1.1.1/quantum-gravity-theory-v1.1.1-win-x64-py314.zip) · [Checksums](https://github.com/Riku-Tono/quantum-gravity-theory/releases/download/v1.1.1/SHA256SUMS.txt) · [Cite](CITATION.cff)

**Can one path separation predict where the correlation changes sign at another?** In this simulation, increasing the separation from 5.5 to 7.75 μm moves the predicted zero by **+0.202215 μm**. A shared environmental force can bias the inferred Diósi–Penrose (DP) regularization width σ even when the shift is easy to detect.

> All results use simulated data. No apparatus calibration or experimental evidence for a gravitational origin is available here.

![Two nominal corrected correlations cross zero at 19.577728 and 19.779943 micrometres.](docs/figures/zero_shift.png)

[Curve data](studies/path_prediction/results/curves.csv) · [Computed roots](studies/sigma_zero/results/geometry.csv) · [Figure script](docs/figures/zero_shift.py)

## Reproduce the results

Extract either ZIP and open a terminal in the directory containing `reproduce.py`. Use **CPython 3.14 with pip**. On Windows, `py -3.14` can replace `python`.

```sh
python -X utf8 -B reproduce.py --setup
```

This verifies the file hashes, installs [NumPy and SciPy](requirements.txt) into a local `.venv-repro` and runs **79 tests in nine suites** against the supplied snapshot. The small ZIP downloads wheels. The offline ZIP includes both wheels for standard Windows x64 CPython 3.14. It does not include Python itself.

For a **numerical replay**, use the following command. It rebuilds studies 1–8 without saved result tables. Study 9 regenerates the main simulations and rechecks selected fits using saved coefficients. Allow extra time and at least 1 GB of free disk space.

```sh
python -X utf8 -B reproduce.py --setup --full
```

The new directory `recomputed-*/study/` contains tables and logs for studies 1–8. Study 9 uses a separate temporary directory and prints its checks. The published results stay intact. [Reproduction details](docs/REPRODUCING.md) cover the comparison tolerances, environment, integrity checks and optional plots and reports.

## What moves and what is measured?

Each of two 10⁻¹⁴ kg spheres occupies two paths separated by **L**. The path axes lie along the line connecting their midpoints, which are **D** apart. We set σ = 10 μm, hold for 5 s and include the finite sphere radius and 64 path exchanges. We combine the two path-qubit correlations XX and YY with an independent estimate of environmental phase noise to obtain **Z**.

The figure shows the expected Z under ideal correction. At L = 5.5 μm, the [uncorrected YY curve](studies/sigma_zero/results/summary.json) has **two** zeros in the 15–30 μm scan, at 16.678 and 19.849 μm. Simply reading off either crossing would bias σ.

| Configuration | L | Sampled distances D | Model zero of Z |
|---|---:|---:|---:|
| A · estimate σ | 5.50 μm | 18.50 and 21.00 μm | 19.577728 μm |
| B · test the prediction | 7.75 μm | 18.75 and 21.00 μm | 19.779943 μm |

We [freeze the prediction from A](studies/path_prediction/results/locked.json) before simulating independent counts at B. Both use the same physical model. In [one six-million-shot example](studies/path_prediction/results/validation.json), A predicted 19.780294 μm and B gave 19.775446 μm without refitting σ. Over 100,000 repetitions, the [central 95% interval for the difference](studies/path_prediction/results/power.csv) was −0.124 to +0.121 μm.

The **no-shift control** translates B's intrinsic curve so that its zero coincides with A's. Rejecting this control only tests that specific prediction. Other environmental models can also shift the zero.

## Could another model pass the same test?

Yes. In [100,000 simulations per model](docs/novelty/comparison.json), **87.966%** of DP runs and **87.713%** of runs with a specially chosen mixture of three Gaussian kernels passed all three checks on signs, shift and agreement with the prediction at B. The shift alone cannot identify the source.

[Study 9](studies/kernel_test/README.md) tests a broader family with up to three nonnegative Gaussian components shared across distances. It combines YY at six distances with XX at 127 μm. With 32 million independent shots per run, σ = 10 μm and a known symmetric environment, the test rejected this family in [95,802 of 100,000 DP simulations](studies/kernel_test/results/width_bound.json).

The 5% false-rejection bound assumes a [numerical separation estimate](studies/kernel_test/width_bound.md) that lacks interval certification. A [continuous mixture](docs/novelty/methods.md) can reproduce the DP kernel exactly under the same coupling assumptions. See the [comparison with prior work](docs/novelty/README.md) and the [illustrated report](docs/pdf/kernel_test_ja.pdf) in Japanese.

## A shift can survive a biased estimate

With seven million shots over 100 cycles, we bracket each measurement block with calibration. We then add an uncorrected correlation rate proportional to L². The two rows show simulated frequencies at σ = 10 μm.

| Extra rate at A | Simulated campaigns | False positive | Shift detection | σ within 1% |
|---|---:|---:|---:|---:|
| [None](studies/drift_study/results/confirm.csv) | 120,000 | 3.65% | 91.99% | 120,000 / 120,000 |
| [+0.00075 s⁻¹](studies/drift_study/results/challenge.csv) | 36,000 | 3.29% | 93.03% | 73.93% |

This motivates a separate sensor that can isolate the L² term without picking up the DP signal. **That selectivity remains unverified.** We simulated three true σ values (9.9, 10.0 and 10.1 μm) and three signed background rates at A (−0.00075, 0 and +0.00075 s⁻¹). The design uses 300,000 regular calibration windows plus the additional 5 s windows below.

| Extra windows | False positive ≤ | Power ≥ | σ within 1% ≥ | Residual in target ≥ | Modeled days |
|---:|---:|---:|---:|---:|---:|
| 1,800 | 4.721% | 90.361% | 96.030% | 58.37% | 423.53 |
| 30,000 | 4.730% | 90.390% | 99.991% | 96.03% | 425.16 |

The first three columns of rates are [simultaneous Monte Carlo limits](studies/l2_calibration/results/summary.json). [Residual coverage](studies/l2_calibration/results/coverage.csv) uses a separate correction for multiple comparisons and the A-equivalent target of **−0.00015 to +0.00053 s⁻¹**. These bounds describe simulation uncertainty within each family. They do not establish a minimum sample size, performance between grid points or the feasibility of the sensor.

The [noise-source study](studies/white_floor/results/sensitivity.csv) illustrates why the mechanism matters. Equal local attenuation at both distances cancels in the noiseless ratio, though it can reduce precision. Omitting correlated thermal scattering at 8 K shifts the estimated σ in A by **+0.109 μm** in that model.

## Explore the nine studies

The linked methods and reports are in Japanese. The first two studies use a transverse geometry. The remaining studies use longitudinal paths to investigate the sign change.

| Question | Methods and code | Results |
|---|---|---|
| How large can YY be under correlated Gaussian phase noise alone? | [Environmental bound](studies/environment_bound/README.md) | [Summary](studies/environment_bound/results/summary.json) · [PDF](docs/pdf/environment_bound_ja.pdf) |
| How sensitive is vibration suppression to path exchange timing? | [Path exchange](studies/path_exchange/README.md) | [Candidates](studies/path_exchange/results/candidates.csv) |
| How does a zero determine σ for finite spheres? | [Inversion](studies/sigma_zero/README.md) | [Geometry](studies/sigma_zero/results/geometry.csv) · [PDF](docs/pdf/sigma_zero_ja.pdf) |
| Does the prediction survive a change in L? | [Holdout test](studies/path_prediction/README.md) | [Power](studies/path_prediction/results/power.csv) · [PDF](docs/pdf/path_prediction_ja.pdf) |
| Which calibration errors matter most? | [Error budget](studies/calibration_spec/README.md) | [Tolerances](studies/calibration_spec/results/tolerances.csv) |
| How does timing affect the test under drift? | [Drift study](studies/drift_study/README.md) | [Stress tests](studies/drift_study/results/challenge.csv) · [PDF](docs/pdf/drift_study_ja.pdf) |
| How many extra calibration windows help? | [L² calibration](studies/l2_calibration/README.md) | [Grid](studies/l2_calibration/results/grid_check.csv) · [PDF](docs/pdf/l2_calibration_ja.pdf) |
| Which noise sources bias σ? | [White noise](studies/white_floor/README.md) | [Sensitivity](studies/white_floor/results/sensitivity.csv) |
| Which Gaussian mixtures can mimic DP? | [Model discrimination](studies/kernel_test/README.md) | [Six distances](studies/kernel_test/results/width_bound.json) · [PDF](docs/pdf/kernel_test_ja.pdf) |

In the separate transverse calculation at 5 s and D = L = 10 μm, the [reference forecast](studies/environment_bound/results/summary.json) gives YY = 0.293957. A symmetric Gaussian environment with an independently established positive cross-rate cap of 0.030 s⁻¹ could give at most 0.225594. Raising the cap to 0.04432612 s⁻¹ (rounded) would already allow the same YY mean. The cap is a design assumption. See the [reference tables](studies/reference/README.md) for the numerical comparison.

## Licenses

Copyright © 2026 Riku Tono.

- **Code** — The original Python source, tests and reproduction scripts use the [MIT License](LICENSE). Keep the copyright and permission notices with copies or substantial portions of the software.
- **Documentation and data** — The original guides, reports, figures and numerical tables use [CC BY 4.0](LICENSES/CC-BY-4.0.txt) wherever copyright or similar rights apply. Credit Riku Tono, link to the [source release](https://github.com/Riku-Tono/quantum-gravity-theory/releases/tag/v1.1.1) and the [license](https://creativecommons.org/licenses/by/4.0/), and indicate any changes.

Third-party material, including the NumPy and SciPy wheels in the offline ZIP, retains its own licenses.

## Citation

Riku Tono (2026). *Predicting a sign change in Diósi–Penrose path correlations* (version 1.1.1) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25768250](https://doi.org/10.5281/zenodo.25768250) · [GitHub release](https://github.com/Riku-Tono/quantum-gravity-theory/releases/tag/v1.1.1) · [CITATION.cff](CITATION.cff)
