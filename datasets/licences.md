# Licence and provenance records

One row per third-party artefact that training or shipping depends on. Each record was read from its primary source
on the date shown, at the revision shown. A model whose licence or data has not been checked does not ship.

## Text encoders (System One), checked 2026-12-07

| Model | Revision | Parameters | Licence (card) | Training data statement | Status |
| --- | --- | --- | --- | --- | --- |
| [`ibm-granite/granite-embedding-30m-english`](https://huggingface.co/ibm-granite/granite-embedding-30m-english) | `9b5b0964` | 30,295,296 | Apache-2.0 | The card lists its sources and says MS MARCO was left out "due to its non-commercial license" | **Default** for Wednesday |
| [`ibm-granite/granite-embedding-107m-multilingual`](https://huggingface.co/ibm-granite/granite-embedding-107m-multilingual) | `d6cffd33` | 106,994,304 | Apache-2.0 | Same statement as the 30M model. The card lists 12 languages (en, ar, cs, de, es, fr, it, ja, ko, nl, pt, zh), including all five Game of Mods languages | Multilingual candidate. Needs vocabulary trimming to fit; the trimmed model is not yet measured |
| [`MongoDB/mdbr-leaf-mt`](https://huggingface.co/MongoDB/mdbr-leaf-mt) | `1ed41b22` | 22,565,376 | Apache-2.0 | The card does not list its training datasets. Data provenance not yet checked | Measured beside the default. Does not ship until its training data is checked |
| [`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M) | `bf8b0566` | 7,559,168 | MIT | Distilled from a sentence-transformer's embeddings; which teacher, and what that teacher trained on, is not yet checked | Speed baseline only |

The comparison behind these picks, with figures not checked here, is internal.

**Rule.** The card's YAML is the licence record unless the repository has a LICENSE file. A conversion tool is
recorded separately from the model it converts: `Blaizzy/mlx-embeddings` is GPL-3.0 (its LICENSE file, checked 2026-12-07), so it is not linked into any
shipped binary.

## Teachers (synthetic labelling), checked 2026-12-07

| Model | Licence | Notes | Status |
| --- | --- | --- | --- |
| `Qwen/Qwen4-35B-A3B` | Apache-2.0 | ~35B MoE core (~3–3.8B active), natively multimodal; run locally for rebalanced character situations | **Approved** for training labels |
| `Qwen/Qwen3.8-27B` | Apache-2.0 | Produced existing E2B-S1 stage-2 training targets (818 situations) | **Approved** (existing split) |
| `Amazon-FMR/Ergo` (open weights) | Amazon Ergo Open-Weights License | No output/training restriction (MaaS >$20M revenue clause only); self-hosted on SageMaker | **Approved** for training labels (self-hosted only; Bedrock stays eval-only under §50.5) |
