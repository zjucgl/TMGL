# TMGL

Official implementation of **TMGL: Learning Time-Aligned Multimodal Clinical Trajectories for Early ICU Mortality Prediction**.

TMGL is a multimodal ICU mortality prediction framework designed around two core constraints of real-world critical care modeling:

- **strict temporal consistency**: all inputs are aligned to a unified ICU admission anchor to avoid future information leakage
- **cross-patient relational reasoning**: patient similarity is modeled with multi-view graphs rather than treating ICU stays as isolated samples

The method combines radiology reports and structured EHR time series, performs text-guided cross-modal interaction, and refines patient representations through multi-view graph learning.

## Overview

Early ICU mortality prediction is difficult because clinical data are both **multimodal** and **time-misaligned**. Structured physiological variables are sampled continuously or at high frequency, while radiology reports are generated sparsely and event-driven. Naive multimodal fusion can therefore introduce temporal leakage or miss fine-grained interaction between text and physiology.

TMGL addresses this by:

1. using **ICU admission time** as the unified anchor
2. constructing **pre/post** multimodal inputs
3. encoding radiology reports with a **frozen LLM**
4. encoding structured observations with a **Bi-LSTM temporal encoder**
5. applying **text-guided cross-modal attention** so radiology semantics can retrieve and aggregate relevant physiological dynamics
6. building **text / time-series / global** patient similarity graphs
7. combining graph-enhanced and patient-specific representations through **residual gated fusion**

The final output is a scalar probability of in-hospital mortality.

## Method At A Glance

### 1. Time-aligned multimodal construction

For each ICU stay, TMGL uses the ICU admission time as the prediction anchor and constructs:

- **text modality**: pre/post radiology reports
- **time-series modality**: pre/post 24-hour structured observations

Discharge summaries are excluded to avoid explicit future-label leakage.

### 2. Text-guided cross-modal representation learning

- a frozen language model encodes the radiology text
- a Bi-LSTM encodes structured physiological trajectories
- cross-modal attention uses **text as query** and **time-series states as key/value**
- pre/post multimodal states are aggregated into a patient-level representation

### 3. Multi-view graph learning

TMGL builds three weighted KNN patient graphs:

- **text graph**
- **time-series graph**
- **global multimodal graph**

These graphs are processed with a graph backbone and fused with **residual gating**, balancing shared group context and patient-specific information.

## Repository Layout

```text
TMGL/
├── README.md
├── requirements.txt
├── train.py
├── build_text_embedding_cache.py
├── configs/
│   └── paper_train_args.txt
├── scripts/
│   ├── prepare_data.sh
│   ├── build_cache.sh
│   └── train_tmgl.sh
└── tmgl/
    ├── data/
    │   ├── db.py
    │   ├── dataset.py
    │   ├── extract_cohort.py
    │   ├── extract_text_features.py
    │   ├── extract_ts_features.py
    │   └── merge_data.py
    ├── models/
    │   ├── llm_encoder.py
    │   ├── ts_encoder.py
    │   ├── fusion.py
    │   ├── graph_builder.py
    │   ├── gnn_models.py
    │   └── predictor.py
    └── utils/
        ├── graph_batching.py
        └── loss.py
```

## Paper-to-Code Mapping

- **Temporal alignment and pre/post input construction**
  - [tmgl/data/extract_text_features.py](tmgl/data/extract_text_features.py)
  - [tmgl/data/extract_ts_features.py](tmgl/data/extract_ts_features.py)
  - [tmgl/data/merge_data.py](tmgl/data/merge_data.py)
- **Frozen LLM text encoder**
  - [tmgl/models/llm_encoder.py](tmgl/models/llm_encoder.py)
- **Bi-LSTM temporal encoder**
  - [tmgl/models/ts_encoder.py](tmgl/models/ts_encoder.py)
- **Text-guided cross-modal attention and temporal aggregation**
  - [tmgl/models/fusion.py](tmgl/models/fusion.py)
  - [tmgl/models/predictor.py](tmgl/models/predictor.py)
- **Multi-view patient graph construction**
  - [tmgl/models/graph_builder.py](tmgl/models/graph_builder.py)
- **Graph learning and residual gated fusion**
  - [tmgl/models/gnn_models.py](tmgl/models/gnn_models.py)
- **End-to-end training loop**
  - [train.py](train.py)

## Data

This code targets **MIMIC-IV** and expects access to:

- ICU stay information
- radiology reports
- chartevents
- labevents

After preprocessing, place the processed files under:

- `data/processed/multimodal_dataset.pkl`
- optional cached text embeddings at `cache/text_embeddings.pkl`

Intermediate artifacts produced by the preprocessing pipeline are:

- `data/processed/cohort_data.csv`
- `data/processed/text_features.csv`
- `data/processed/ts_features.pkl`

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you build the cohort directly from PostgreSQL, set:

```bash
export MIMICIV_DB_USER=ubuntu
export MIMICIV_DB_PASS=your_password
export MIMICIV_DB_HOST=/var/run/postgresql
export MIMICIV_DB_PORT=5432
export MIMICIV_DB_NAME=mimiciv
```

## Preprocessing Pipeline

### Step 1: extract and merge the multimodal dataset

```bash
bash scripts/prepare_data.sh
```

This script runs:

1. ICU cohort extraction
2. radiology report extraction and cleaning
3. structured time-series extraction
4. multimodal sample merging

### Step 2: build cached text embeddings

```bash
bash scripts/build_cache.sh
```

By default this uses a local `Qwen2.5-3B` checkpoint under `models/Qwen2.5-3B`.
You can override the encoder path with:

```bash
LLM_MODEL=/path/to/local/model bash scripts/build_cache.sh
```

## Training

### Default TMGL training

```bash
bash scripts/train_tmgl.sh
```

### Multi-GPU training

```bash
NUM_GPUS=2 bash scripts/train_tmgl.sh
```

### Inspect all configurable options

```bash
python train.py --help
```

## Paper Configuration

The public release defaults are aligned with the TMGL paper:

- `--split_by subject`
- `--cross_modal_mode cross_attn`
- `--temporal_mode concat`
- `--classifier_mode gnn`
- `--graph_views text,ts,global`
- `--graph_layer_type gcn`
- `--ts_encoder_type lstm`
- `--ts_bidirectional`
- `--monitor_metric pr_auc`

See also:

- [configs/paper_train_args.txt](configs/paper_train_args.txt)

## Notes

- The code supports both raw-text encoding and cached text-embedding training.
- Several switches used for ablation studies are still exposed through `train.py`.
- This public release focuses on the **core TMGL pipeline** rather than all paper-analysis utilities used for visualization and supplementary figures.

## Citation

If you use this codebase, please cite the TMGL paper. A BibTeX entry can be added here once the author list and venue metadata are finalized.
