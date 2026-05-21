# Latent Onset Threshold Sensitivity Report

This report checks whether latent onset alignment depends heavily on the chosen cosine-distance threshold.

## Thresholds

| Threshold name | Value |
|---|---:|
| p90 | 0.015474 |
| p95 | 0.028484 |
| p99 | 0.046442 |
| mean_plus_2std | 0.023710 |
| mean_plus_3std | 0.033758 |
| mean_plus_4std | 0.043806 |
| chosen_original_rule_max_p95_mean3std | 0.033758 |

## Overall sensitivity

| Threshold | Exact | Within 1 | Within 2 | Miss rate | Late rate | Early rate | Mean abs error |
|---|---:|---:|---:|---:|---:|---:|---:|
| p90 | 0.7519 | 0.9673 | 0.9692 | 0.0250 | 0.1731 | 0.0500 | 0.2426 |
| p95 | 0.5692 | 0.8327 | 0.8385 | 0.1558 | 0.2500 | 0.0250 | 0.3462 |
| p99 | 0.3808 | 0.5712 | 0.5808 | 0.4115 | 0.2019 | 0.0058 | 0.4020 |
| mean_plus_2std | 0.6096 | 0.9000 | 0.9038 | 0.0904 | 0.2712 | 0.0288 | 0.3467 |
| mean_plus_3std | 0.5038 | 0.7577 | 0.7615 | 0.2327 | 0.2462 | 0.0173 | 0.3634 |
| mean_plus_4std | 0.3981 | 0.5942 | 0.6058 | 0.3865 | 0.2096 | 0.0058 | 0.4013 |
| chosen_original_rule_max_p95_mean3std | 0.5038 | 0.7577 | 0.7615 | 0.2327 | 0.2462 | 0.0173 | 0.3634 |

## Exact onset by intervention type

| Threshold | issue_type_change | state_change | event_removal | temporal_reorder |
|---|---:|---:|---:|---:|
| p90 | 1.0000 | 0.4706 | 0.6371 | 0.9040 |
| p95 | 1.0000 | 0.1691 | 0.2419 | 0.8640 |
| p99 | 1.0000 | 0.0221 | 0.0242 | 0.4560 |
| mean_plus_2std | 1.0000 | 0.1912 | 0.3548 | 0.8960 |
| mean_plus_3std | 1.0000 | 0.0809 | 0.1371 | 0.7920 |
| mean_plus_4std | 1.0000 | 0.0221 | 0.0403 | 0.5120 |
| chosen_original_rule_max_p95_mean3std | 1.0000 | 0.0809 | 0.1371 | 0.7920 |

## Interpretation

If the qualitative pattern remains stable across thresholds, then the latent onset conclusion is robust: embeddings align strongly with issue-type changes but weakly with state-change and event-removal interventions.