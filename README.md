# DynaKRAG

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue.svg)](https://aaai.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2607.06507-b31b1b.svg)](https://arxiv.org/abs/2607.06507)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **DynaKRAG: A Unified Framework for Learnable Evidence Control in Multi-Hop Retrieval-Augmented Generation** (*Proceedings of the AAAI Conference on Artificial Intelligence, AAAI 2027*).

**Authors:** Chenyu Zhou¹, Yaqi Wu¹\*, Xiaolei Guo¹\*, Jiaqi Huang¹, Xianfa Zhang², Junxu Zhang², Zhuo Yu², Zhubo Shi³, Jianghao Lin¹†, Dongdong Ge¹

¹ Shanghai Jiao Tong University · ² Shanghai Aircraft Manufacturing Co., Ltd. · ³ Tongji University  
\* Equal contribution · † Corresponding author (`{chenyuzhou, linjianghao, ddge}@sjtu.edu.cn`)

---

## Overview

Multi-hop retrieval-augmented generation (RAG) requires coordinating retrieval, query reformulation, sufficiency checking, stopping, and context preparation over an evolving evidence state. **DynaKRAG** decouples evidence control into three cleanly separated layers:

1. **Deterministic Action-Validity & Budget Layer** (`dynakrag/state.py`): Constructs the executable subset $\mathcal{A}(s_t)$ from observable state prerequisites and retrieval-call limits before any model scoring.
2. **Learned State-Conditioned Controller** (`dynakrag/controller.py`, `dynakrag/features.py`):
   - **Continuation Gate $g(s_t)$** (Eq. 4): Three random forests estimating continuation probability $p_{\mathrm{cont}}$, expected answer F1 gain, and premature-stop risk $p_{\mathrm{bad}}$, with thresholds $(\tau_p, \tau_b, \tau_C)$ calibrated on a held-out 20% question-level split.
   - **Action-Advantage Scorer $\widehat{A}_\theta(s, a)$** (Eqs. 1–3): A 300-tree random-forest regressor trained on stop-normalized counterfactual support-recall advantages, including two-step delayed supervision for negative `sufficiency_check` actions via the enabled `gap_query`.
3. **Optional Terminal Evidence Compression** (`dynakrag/prompts.py`, `dynakrag/engine.py`): Extracts answer-focused supporting snippets (`answer_focused` on HotpotQA / 2Wiki; `answer_focused_fact_table` on MuSiQue) once acquisition finishes, reducing final answer-generation prompt length by 54.4–71.5% on Qwen2.5-7B.

All inference decisions use strictly observable evidence-state features; gold answers and supporting-fact annotations are used exclusively during offline training-label construction and evaluation.

![DynaKRAG Overview](assets/overview.png)

### Seven Atomic Evidence Operations

| Operation | Symbol | Role | Phase |
| :--- | :---: | :--- | :--- |
| `retrieve_more` | $\mathcal{R}$ | Advance the RRF-fused BM25 + BGE initial retrieval frontier | Loop |
| `gap_query` | $\mathcal{G}$ | Turn an identified missing-information gap into a dense retrieval query | Loop |
| `rewrite_query` | $\mathcal{W}$ | Reformulate a concise next-hop dense query from current evidence | Loop |
| `bridge_entity_expand` | $\mathcal{B}$ | Expand dense retrieval around capitalized bridge entities in current evidence | Loop |
| `sufficiency_check` | $\mathcal{S}$ | Judge whether current evidence suffices; record missing gap if negative | Loop |
| `stop_answer` | $\mathcal{T}$ | Terminate acquisition directly without another retrieval operation | Loop |
| `compress_answer_evidence` | $\mathcal{C}$ | Compress accumulated passages into compact answer-focused evidence snippets | Terminal |

---

## Main Results (AAAI 2027)

Evaluation on the complete official evaluation splits of **HotpotQA** (7,405 questions), **2WikiMultihopQA** (12,576 questions), and **MuSiQue** (2,417 questions). Controllers are trained on 1,000 disjoint training questions using **Qwen2.5-7B-Instruct** trajectories and transferred zero-shot to **GPT-4o-mini** and **Llama-3.1-8B-Instruct** without target-backbone retraining.

### Full System Performance (Table 1)

| Backbone | HotpotQA EM / F1 / Tok | 2Wiki EM / F1 / Tok | MuSiQue EM / F1 / Tok |
| :--- | :---: | :---: | :---: |
| **Qwen2.5-7B-Instruct** | **0.4732** / **0.5998** / 2373.1 | **0.4587** / **0.5340** / 3077.9 | **0.1986** / **0.3061** / 3082.3 |
| **GPT-4o-mini** *(zero-shot transfer)* | **0.4922** / **0.6218** / 1588.5 | **0.5545** / **0.6391** / 2169.0 | **0.2635** / **0.3977** / 2499.9 |
| **Llama-3.1-8B-Instruct** *(zero-shot transfer)* | **0.3742** / **0.4876** / 1868.6 | **0.3201** / **0.3933** / 2915.0 | **0.1514** / **0.2391** / 3254.6 |

- Ranks first in both EM and F1 in all 9 dataset–backbone settings.
- Relative to matched-backbone S2G-RAG, improves F1 across all 9 settings with **10.1–34.3% fewer total tokens** and **15.1–43.4% fewer retrieval calls**.

### Factorized Controller Ablations on Qwen2.5-7B (Table 2, F1)

| Variant | Learned Adv. Rank | Learned Cont. | HotpotQA | 2Wiki | MuSiQue |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DynaKRAG (full)** | ✓ | ✓ | **0.5998** | **0.5340** | **0.3061** |
| Uniform-valid | ✗ | ✓ | 0.5722 | 0.5127 | 0.2937 |
| Fixed horizon | ✓ | ✗ | 0.5919 | 0.5318 | 0.2992 |
| Uniform + fixed | ✗ | ✗ | 0.5762 | 0.5156 | 0.2957 |
| No sufficiency | ✓ | ✓ | 0.5835 | 0.4623 | 0.2800 |
| No compression *(Raw)* | ✓ | ✓ | 0.5826 | 0.4963 | 0.3008 |

---

## Repository Structure

```text
DynaKRAG/
├── assets/
│   └── overview.png           # System overview figure
├── configs/
│   ├── hotpotqa.yaml          # HotpotQA hyperparameters (answer_focused, max_snippets=8)
│   ├── 2wiki.yaml             # 2Wiki hyperparameters (answer_focused, max_snippets=8)
│   └── musique.yaml           # MuSiQue hyperparameters (answer_focused_fact_table, max_snippets=12)
├── dynakrag/
│   ├── state.py               # Observable EvidenceState, 7 atomic ops, validity & budget filters
│   ├── features.py            # Strictly observable state/action & continuation feature extractors
│   ├── controller.py          # AdvantageScorer (Eqs. 1–3) & ContinuationGate (Eq. 4 + calibration)
│   ├── prompts.py             # Control, compression, and final-answer prompts & JSON parsers
│   ├── engine.py              # Algorithm 1 loop & counterfactual training-label builders
│   ├── retrieval.py           # Hybrid BM25 + BGE-large-en-v1.5 FAISS retriever & RRF fusion
│   ├── llm.py                 # OpenAI-compatible / vLLM client with token accounting
│   ├── metrics.py             # EM, token F1, support recall, paired bootstrap & Holm correction
│   └── cli.py                 # 4-stage training & inference CLI
├── scripts/
│   └── serve_vllm.sh          # Helper to launch an OpenAI-compatible vLLM server
└── tests/
    └── test_dynakrag.py       # CPU-only unit & end-to-end tests (including non-leakage checks)
```

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate

# Core package (controller, inference engine, CLI, in-memory retriever)
pip install -e .

# Optional: full hybrid BGE-large-en-v1.5 + FAISS + BM25 retrieval and test suite
pip install -e ".[retrieval,dev]"
```

---

## Quickstart

### 1. Prepare Data Files

Place JSONL splits under `data/<dataset>/` (`hotpotqa`, `2wiki`, or `musique`):

- **Corpus (`corpus.jsonl`)**: one JSON object per line with `{"doc_id": "...", "title": "...", "text": "..."}`.
- **Training split (`train_1000.jsonl`)**: 1,000 examples disjoint from dev, each with `{"id": "...", "question": "...", "answer": "...", "supporting_titles": ["..."]}`.
- **Evaluation split (`dev_*.jsonl`)**: official HotpotQA / 2Wiki / MuSiQue dev questions with `id`, `question` (and optional `answer`, `supporting_titles` for metric reporting).
- **Hybrid index (optional for GPU runs)**: prebuilt `BAAI/bge-large-en-v1.5` inner-product FAISS index (`bge_large_en_v1_5.faiss`) and precomputed RRF initial frontiers (`rrf_frontiers.jsonl`). If `faiss_index_path` is absent, the CLI automatically falls back to `InMemoryRetriever` over `corpus.jsonl`.

### 2. Start an OpenAI-Compatible Backbone Server

```bash
# Local vLLM server (e.g., Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct)
bash scripts/serve_vllm.sh Qwen/Qwen2.5-7B-Instruct 8000
```

For hosted OpenAI-compatible endpoints (e.g., `gpt-4o-mini`), set `OPENAI_API_KEY` and point `generation.base_url` and `generation.model` in the YAML config.

### 3. Train Controller & Run Evaluation

```bash
# Stage 1: Construct counterfactual action-advantage and continuation labels on train_1000
python -m dynakrag --config configs/hotpotqa.yaml --stage build_labels

# Stage 2: Fit the 300-tree action-advantage regressor (80/20 question-level split)
python -m dynakrag --config configs/hotpotqa.yaml --stage train_advantage

# Stage 3: Fit the 3-forest continuation gate and calibrate (tau_p, tau_b, tau_C)
python -m dynakrag --config configs/hotpotqa.yaml --stage train_continuation

# Stage 4: Run Algorithm 1 inference and compute EM / F1 / token usage
python -m dynakrag --config configs/hotpotqa.yaml --stage infer
```

To run **zero-shot backbone transfer**, keep the Qwen-trained `models.advantage_path` and `models.continuation_path` in the config, update `generation.model` / `generation.base_url`, and execute `--stage infer`.

To reproduce **factorized ablations** (Table 2), edit `configs/<dataset>.yaml`:
- **Raw (no compression)**: `controller.compression.enabled: false`
- **Uniform-valid**: `controller.action_selection: uniform_valid`
- **Fixed horizon**: `controller.fixed_horizon: true`
- **No sufficiency**: remove `sufficiency_check` (and `gap_query`) from `controller.action_set`

### 4. Run Unit Tests

All unit and end-to-end tests run on CPU without external model weights or network calls:

```bash
pytest -v
```

---

## Citation

If you find DynaKRAG useful in your research, please cite:

```bibtex
@inproceedings{zhou2027dynakrag,
  title     = {DynaKRAG: A Unified Framework for Learnable Evidence Control in Multi-Hop Retrieval-Augmented Generation},
  author    = {Zhou, Chenyu and Wu, Yaqi and Guo, Xiaolei and Huang, Jiaqi and Zhang, Xianfa and Zhang, Junxu and Yu, Zhuo and Shi, Zhubo and Lin, Jianghao and Ge, Dongdong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2607.06507}
}
```

---

## Acknowledgments

Zhou's research is partially supported by the National Natural Science Foundation of China (NSFC) [Grant NSFC-726B2026] and the Shanghai Institute for Mathematics and Interdisciplinary Sciences (SIMIS) [Grant SIMIS-ID-26-AMS-007]. Lin's research is partially supported by the National Natural Science Foundation of China (NSFC) [Grant NSFC-624B2096, 72542012, 72595872]. Ge's research is partially supported by the National Natural Science Foundation of China (NSFC) [Grant NSFC-72225009, 72688301, 72394360, 72394365].
