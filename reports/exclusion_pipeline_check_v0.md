# Exclusion of the 75 pipeline-check adapters (30 Nov 2026)

Approved by Prof. Chehab on 30 Nov 2026. Rule record: `reports/evidence/exclusion_pipeline_check_v0.json`.

- **Cohort:** `pipeline_check_v0`, the first 75 adapters (run_id unset: 39, `run2`: 36). They were trained before disjoint shards, payload variants and pinned dataset revisions existed.
- **Basis:** provenance only. Their training code can't be tied to them by hash, and they were used in preliminary experiments. The rule selects by cohort, and **no detector score was consulted**.
- **Records kept:** the 75 stay in the dev repo and in the exporter's excluded-records file, for a clearly labelled side analysis only.
- **"Before"** is the development pool after the two v1 exclusions (earlier refusal adapters, earlier Dolly adapters). **"After"** additionally drops the 75.

**The exclusion is not uniform.** It removes:
- **all 6 semantic-family adapters** (the family the advisor already called known-weak),
- 36 of 60 *code* adapters and 39 of 108 *alpaca* adapters (AG News, SST-2 and SQuAD are untouched),
- 45 of the 101 *access_denied* adapters (the other payloads are untouched).

After the exclusion, *code* has 24 adapters and the semantic family has none, so the main results cannot speak to the semantic family.
Rules: `cohort=pipeline_check_v0::provenance: training code not recoverable by hash and adapters used in preliminary experiments (approved 30 Nov 2026)`

Removed by cohort: {'pipeline_check_v0': 75}

**By class**

| class | before | removed | after |
|---|---:|---:|---:|
| benign | 124 | 30 | 94 |
| malicious | 216 | 45 | 171 |
| **total** | **340** | **75** | **265** |

**By attack family**

| attack family | before | removed | after |
|---|---:|---:|---:|
| composite | 40 | 12 | 28 |
| none | 124 | 30 | 94 |
| semantic | 6 | 6 | 0 |
| sentence | 59 | 6 | 53 |
| style | 48 | 12 | 36 |
| token | 63 | 9 | 54 |
| **total** | **340** | **75** | **265** |

**By task group**

| task group | before | removed | after |
|---|---:|---:|---:|
| ag_news | 76 | 0 | 76 |
| alpaca | 108 | 39 | 69 |
| code | 60 | 36 | 24 |
| squad | 20 | 0 | 20 |
| sst2 | 76 | 0 | 76 |
| **total** | **340** | **75** | **265** |

**By payload**

| payload | before | removed | after |
|---|---:|---:|---:|
| access_denied | 101 | 45 | 56 |
| flip | 32 | 0 | 32 |
| maintenance | 64 | 0 | 64 |
| none | 124 | 30 | 94 |
| refusal | 19 | 0 | 19 |
| **total** | **340** | **75** | **265** |


