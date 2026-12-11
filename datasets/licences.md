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
| [`jhu-clsp/ettin-encoder-32m`](https://huggingface.co/jhu-clsp/ettin-encoder-32m) | `1b8ba064` | 32,032,000 | MIT | Open 2T-token ModernBERT pretraining corpus (Ettin suite, JHU CLSP) | Clean MIT ModernBERT base |
| [`dleemiller/EttinX-nli-xs`](https://huggingface.co/dleemiller/EttinX-nli-xs) | `802360b6` | 32,032,131 | MIT | Fine-tuned from `jhu-clsp/ettin-encoder-32m` on `dleemiller/all-nli-distill` (AllNLI = MultiNLI + SNLI). **Share-alike caveat:** SNLI is CC-BY-SA-4.0 and parts of MultiNLI draw from mixed/share-alike sources (e.g. OANC/Wikipedia); not cleared for commercial weight redistribution without legal review | **Research / comparison** until NLI data provenance is cleared |
| [`nreimers/MiniLM-L6-H384-uncased`](https://huggingface.co/nreimers/MiniLM-L6-H384-uncased) | `3276f0fa` | 22,713,216 | MIT | 6-layer pruned version of `microsoft/MiniLM-L12-H384-uncased` (every second layer; task-agnostic MiniLM distillation from BERT-base on Wikipedia + BookCorpus; zero MNLI task transfer) | **Clean MIT `H=384` N1 candidate (Mac/iPad)** (`23.71 MiB` MLX INT8 / `21.92 MiB` Core ML INT8; `b=5, T=320`: M4 Max `14.52 ms`, iPad Pro M1 `17.43 ms`, A18 Pro `20.48 ms p95`) |
| [`microsoft/xtremedistil-l6-h256-uncased`](https://huggingface.co/microsoft/xtremedistil-l6-h256-uncased) | `8d58f0e6` | 12,750,080 | MIT (`LICENSE` file) | Official Microsoft XtremeDistilTransformers (arXiv:2106.04563) task-agnostic L6-H256 checkpoint. **MNLI provenance caveat:** arXiv:2106.04563 documents using MNLI-EN as a stage-2 task-transfer source task during task-agnostic distillation, and MultiNLI contains mixed-licence/share-alike subsets (see `MiniLM-L6-mnli-binary` below) | **MIT research / candidate** (`13.00 MiB` MLX INT8 / `12.30 MiB` Core ML INT8); commercial redistribution requires legal sign-off on MNLI task-transfer provenance |
| [`microsoft/xtremedistil-l6-h384-uncased`](https://huggingface.co/microsoft/xtremedistil-l6-h384-uncased) | `359df7d5` | 22,713,216 | MIT (`LICENSE` file, checked 2026-12-11) | Official Microsoft XtremeDistilTransformers (arXiv:2106.04563) task-agnostic L6-H384 checkpoint (same paper and **MNLI task-transfer provenance caveat** as `l6-h256-uncased` above) | **MIT research / candidate** (`23.14 MiB` MLX INT8 / `21.8 MiB` Core ML INT8); commercial redistribution requires legal sign-off on MNLI task-transfer provenance |
| [`MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33`](https://huggingface.co/MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33) | `main` | 12,750,594 | MIT (card) | Fine-tuned on 33 NLI/classification datasets including ANLI (CC-BY-NC-4.0) and SNLI (CC-BY-SA-4.0) | **Non-shipping diagnostic** only (ANLI NC) |
| [`MoritzLaurer/MiniLM-L6-mnli-binary`](https://huggingface.co/MoritzLaurer/MiniLM-L6-mnli-binary) | `dcf5730f` | 22,713,986 | *(none in card YAML)* | Fine-tuned from MiniLM-L6 on MultiNLI. Lacks an explicit YAML licence tag on the fine-tuned repo, **and MultiNLI itself contains mixed-licence / share-alike genre subsets** — so fine-tuning in-house on MultiNLI does not automatically guarantee a clean commercial licence | **Research / comparison** only; clean commercial NLI requires training in-house on verified permissive or synthetic-only NLI data |
| [`MoritzLaurer/MiniLM-L6-mnli-fever-docnli-ling-2c`](https://huggingface.co/MoritzLaurer/MiniLM-L6-mnli-fever-docnli-ling-2c) | `main` | 22,713,986 | *(none in card YAML)* | Includes ANLI (CC-BY-NC-4.0) and FEVER (CC-BY-SA-3.0) | **Non-shipping diagnostic** only (ANLI NC) |

The comparison behind these picks, with figures not checked here, is internal.

**Rule.** The card's YAML is the licence record unless the repository has a LICENSE file. A conversion tool is
recorded separately from the model it converts: `Blaizzy/mlx-embeddings` is GPL-3.0 (its LICENSE file, checked 2026-12-07), so it is not linked into any
shipped binary.

## Teachers (synthetic labelling), checked 2026-12-07

| Model | Licence | Notes | Status |
| --- | --- | --- | --- |
| `Qwen/Qwen4-35B-A3B` | Apache-2.0 | ~35B MoE core (~3–3.8B active), natively multimodal; run locally or via ToS-verified AkashML (`$0.06/$0.36` per 1M) for scenario authoring & rebalanced character situations | **Approved** for authoring & training labels |
| `openai/gpt-oss-120b` | Apache-2.0 | Verified `license:apache-2.0` on HF API (2026-12-08); served via ToS-verified AkashML (`$0.03/$0.187` per 1M); used for unlabelled GoM scene authoring only (labels produced independently by Ergo `K=3`) | **Approved** (superseded by `Qwen/Qwen4-35B-A3B:akashml` as default author) |
| `Qwen/Qwen3.8-27B` | Apache-2.0 | Produced existing E2B-S1 stage-2 training targets (818 situations) | **Approved** (existing split) |
| `Amazon-FMR/Ergo` (open weights) | Amazon Ergo Open-Weights License | No output/training restriction (MaaS >$20M revenue clause only); self-hosted on SageMaker or via a ToS-verified open-weights provider below | **Approved** for training labels (Bedrock stays eval-only under §50.5) |

## Hugging Face Router providers for `Amazon-FMR/Ergo`, checked 2026-12-07

Queried live from `https://router.huggingface.co/v1/models` and checked against each provider's primary-source Terms of Service. Always pin `--provider` explicitly in `evaluation/decision_eval/run.py` so requests never silently fall back to Bedrock.

| Provider (`--provider`) | Pricing (in / out / cache per 1M) | Structured / logprobs / reasoning | Primary-source ToS check (2026-12-07) | Status |
| --- | --- | --- | --- | --- |
| `akashml` (AkashML) | $1.00 / $3.00 / $0.03 (`fp4`) | Yes / Yes / Yes | `akashml.com/terms` §4.1–§4.3: no prohibition on using outputs to train or distill models; host nodes prohibited from training on user inputs/outputs | **Approved** (used Dec 7–8; removed from HF Router Ergo list as of 2026-12-10) |
| `wafer` (Wafer) | $1.00 / $3.00 / $0.03 (`mxfp4`) | Yes / Yes / Yes | `wafer.ai/terms` (re-checked 2026-12-10): users retain ownership of prompts/outputs subject to upstream model licence; *"You may not use outputs from the Service to train, fine-tune, or develop a competing inference or model-hosting service."* Arkavo Cognition is an on-device cognitive/consumer runtime, not a competing inference/hosting service | **Approved fallback** (non-competing scope confirmed 2026-12-10; used for `stage2` `should_speak`, `dialogue_intent`, `ambient_topic`, `commit_flag`, and `trust_shift` relabelling; `$6.45` Wafer spend) |
| `relace` (Relace) | $0.80 / $2.50 / $0.03 (`mxfp4`) | Yes / Yes / Yes | `relace.ai/legal/terms-of-use`: broad *"competitive with the Company or for other commercial purposes, is expressly prohibited"* clause (likely web-content boilerplate, but unclarified) | **Evaluation-only** until clarified |
| `reka` (Reka) | $1.00 / $3.00 / $0.10 | Yes / Yes / Yes | Reka Terms of Use explicitly prohibit using outputs for model distillation or competing models | **Blocked** for training (`--eval-only` only) |
| `amazon-bedrock` (Bedrock) | $1.00 / $3.00 / $0.03 | Yes / No / Yes | AWS Service Terms §50.5 restricts training on outputs without AWS permission | **Blocked** for training (`--eval-only` only) |

## Perception & World-Model Reference (V-JEPA 2 / 2.1), checked 2026-12-08

| Artefact | Revision | Parameters | Licence (primary source) | Caveat | Status |
| --- | --- | --- | --- | --- | --- |
| [`facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2) | `204698b45b37` | Code (ViT-B 80M / ViT-L 300M / ViT-g 1B / ViT-G 2B) | MIT (`LICENSE` file; 3 video-aug helpers under Apache-2.0) | V-JEPA 2.1 `.pt` checkpoints (`vjepa2_1_vitb_dist_vitG_384.pt`, `vjepa2_1_vitl_dist_vitG_384.pt`) are hosted on `dl.fbaipublicfiles.com` without an explicit checkpoint-weights licence statement (unlike V-JEPA 2.0 HF cards such as `facebook/vjepa2-vitl-fpc64-256` `b3c1679b`, which carry `license: mit`) | **Research-only** reference pending Meta checkpoint-licence confirmation |
| [`dgrauet/vjepa2-mlx`](https://github.com/dgrauet/vjepa2-mlx) | `5c7e5bca8e49` | MLX port (2.1 & 2.0) | MIT (`LICENSE` file; GitHub reports `NOASSERTION` due to custom preamble before MIT text) | Third-party port; parity against `facebookresearch/vjepa2` must be verified locally before relying on it | **Research-only** MLX reference after local parity verification |
| [`dgrauet/vjepa-2.1-vitl-mlx`](https://huggingface.co/dgrauet/vjepa-2.1-vitl-mlx) | `b0674736` | ~300M (+ predictor) | Card YAML `mit` (third-party conversion of Meta's 2.1 ViT-L checkpoint) | Inherits Meta V-JEPA 2.1 checkpoint licence caveat above | **Research-only** |
