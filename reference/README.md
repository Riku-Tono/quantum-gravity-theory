# YY and XX reference tables

[yy_tables.zip](yy_tables.zip) contains numerical columns from an earlier simulation. There are no measurements, scripts or reports in this archive. The table order and decimal strings are preserved. [study.py](../environment_bound/study.py) recomputes four correlations per row and rejects absolute errors above 1e-12.

| CSV inside the archive | Rows | Comparison |
|---|---:|---|
| results/time.csv | 21,014 | DP and matched control at each time |
| results/distance.csv | 351 | DP and control at 5 s |
| results/noise.csv | 246 | DP and control at 5 s |

The source simulation archive had SHA-256 `6e3ea5b9d172526d8b588d945f9cbd4baac81de5f627f7e6870e588fb922ce51`. The verification field in [summary.json](../environment_bound/results/summary.json) records the hash of the redistributed numerical subset. Both comparisons cover 86,444 values with maximum absolute error 1.033 × 10⁻¹⁴ or less.
