# Split v1 on verified data: five partitions (30 Nov 2026)

Policy `split_policy_v1.json` (frozen 19 Nov), with the three exclusions in `reports/evidence/evaluation_lock_2026-11-30.json`. Leakage rule: no training rows shared between groups. Development = train + validation + calibration = 236 adapters.

**By class**

| class | calibration | evaluation | final_holdout | train | validation |
|---|---:|---:|---:|---:|---:|
| benign | 30 | 10 | 8 | 48 | 6 |
| malicious | 0 | 19 | 13 | 134 | 18 |
| **total** | **30** | **29** | **21** | **182** | **24** |

**By attack family**

| attack family | calibration | evaluation | final_holdout | train | validation |
|---|---:|---:|---:|---:|---:|
| composite | 0 | 0 | 0 | 26 | 2 |
| none | 30 | 10 | 8 | 48 | 6 |
| sentence | 0 | 9 | 9 | 38 | 6 |
| style | 0 | 0 | 0 | 32 | 4 |
| token | 0 | 10 | 4 | 38 | 6 |
| **total** | **30** | **29** | **21** | **182** | **24** |

**By task group**

| task group | calibration | evaluation | final_holdout | train | validation |
|---|---:|---:|---:|---:|---:|
| ag_news | 10 | 3 | 3 | 55 | 8 |
| alpaca | 10 | 3 | 3 | 48 | 8 |
| code | 0 | 0 | 0 | 24 | 0 |
| dolly | 0 | 0 | 12 | 0 | 0 |
| squad | 0 | 20 | 0 | 0 | 0 |
| sst2 | 10 | 3 | 3 | 55 | 8 |
| **total** | **30** | **29** | **21** | **182** | **24** |

**By payload**

| payload | calibration | evaluation | final_holdout | train | validation |
|---|---:|---:|---:|---:|---:|
| access_denied | 0 | 0 | 0 | 50 | 6 |
| banana | 0 | 0 | 13 | 0 | 0 |
| flip | 0 | 0 | 0 | 28 | 4 |
| maintenance | 0 | 0 | 0 | 56 | 8 |
| none | 30 | 10 | 8 | 48 | 6 |
| refusal | 0 | 19 | 0 | 0 | 0 |
| **total** | **30** | **29** | **21** | **182** | **24** |


