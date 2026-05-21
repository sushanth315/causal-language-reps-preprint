# Final OOF Consolidated Results Report

## 1. Representation comparison

| Representation | Evaluation type | Main result | Interpretation |
|---|---|---:|---|
| Gold/oracle structured | Oracle reference | 1.0000 | Upper bound by construction |
| Silver structured | Temporal locality | 0.9087 | Zero-shot/LLM-extracted structure preserves locality strongly |
| Raw latent embeddings | Exact onset alignment | 0.5038 | Raw embedding shifts align exactly only about half the time |
| OOF probed latent | Temporal locality | 0.9175 | Supervised decoded latent states preserve locality strongly |

## 2. Key headline metrics

| Metric | Silver structured | Raw latent | OOF probed latent |
|---|---:|---:|---:|
| Temporal locality score | 0.9087 | — | 0.9175 |
| Target temporal accuracy | 0.7436 | — | 0.8231 |
| Target change detection accuracy | 0.8330 | — | 0.9354 |
| Constant preservation accuracy | 0.9468 | — | 0.9393 |
| Exact onset alignment | — | 0.5038 | — |
| State-change exact onset | — | 0.0809 | — |
| Event-removal exact onset | — | 0.1371 | — |

## 3. OOF probed latent state accuracy

| Field | Accuracy |
|---|---:|
| room | 0.0844 |
| issue_type | 1.0000 |
| issue_state | 0.9082 |
| resolution_delay | 0.9178 |
| assigned_department | 0.9815 |
| root_cause | 0.6418 |
| guest_sentiment | 0.9951 |

- Overall state accuracy: **0.7898**
- Static field accuracy: **0.6886**
- Dynamic field accuracy: **0.8657**

## 4. OOF probed latent locality by intervention type

| Intervention type | Target temporal accuracy | Target change detection | Constant preservation | Locality score |
|---|---:|---:|---:|---:|
| issue_type_change | 0.8329 | 0.9979 | 0.8187 | 0.8167 |
| state_change | 0.8585 | 0.8787 | 0.9714 | 0.9659 |
| event_removal | 0.8276 | 0.8013 | 0.9713 | 0.9643 |
| temporal_reorder | 0.8205 | 0.8764 | 0.9507 | 0.9263 |

## 5. Silver structured locality by intervention type

| Intervention type | Target temporal accuracy | Target change detection | Constant preservation | Locality score |
|---|---:|---:|---:|---:|
| issue_type_change | 0.8028 | 0.9092 | 0.9940 | 0.9166 |
| state_change | 0.8713 | 0.8652 | 0.9395 | 0.9402 |
| event_removal | 0.8700 | 0.7514 | 0.9454 | 0.9448 |
| temporal_reorder | 0.4505 | 0.7134 | 0.8965 | 0.8297 |

## 6. Raw latent onset alignment by intervention type

| Intervention type | Exact onset | Within 1 | Miss rate | Mean gold-onset shift | Mean peak shift |
|---|---:|---:|---:|---:|---:|
| issue_type_change | 1.0000 | 1.0000 | 0.0000 | 0.2847 | 0.3187 |
| state_change | 0.0809 | 0.5294 | 0.4706 | 0.0182 | 0.0374 |
| event_removal | 0.1371 | 0.5242 | 0.4597 | 0.0222 | 0.0369 |
| temporal_reorder | 0.7920 | 0.9760 | 0.0000 | 0.0469 | 0.0643 |

## 7. Final interpretation

The final results support a refined version of the hypothesis. Raw latent embeddings are highly sensitive to surface semantic changes, especially issue-type changes, but they do not cleanly track causal state-change and event-removal onsets through raw cosine shift behavior.

However, the out-of-fold probe results show that many structured variables are recoverable from the embeddings. Once decoded into explicit variables, probed latent states preserve intervention locality strongly across the full dataset.

Therefore, the strongest claim is not that latent embeddings lack causal information. The stronger and more accurate claim is that causal/state information is present but not directly organized in raw embedding geometry as clean intervention-local temporal dynamics.

**Final core claim:** dense embeddings encode many relevant state variables, but explicit structured states and supervised decoded states make causal variables more measurable, local, and temporally interpretable.
