# TMGL

Official code organization for **TMGL: Learning Time-Aligned Multimodal Clinical Trajectories for Early ICU Mortality Prediction**.

This repository packages the code used to build the TMGL pipeline described in the paper:

- strict ICU-admission-centered temporal alignment
- pre/post radiology text construction
- pre/post 24-hour structured time-series extraction
- frozen LLM text encoder
- Bi-LSTM temporal encoder
- text-guided cross-modal attention
- multi-view patient graph learning with residual gated fusion

## Paper-to-code mapping

- **Strict temporal alignment and pre/post input construction**
  - [tmgl/data/extract_text_features.py](tmgl/data/extract_text_features.py)
  - [tmgl/data/extract_ts_features.py](tmgl/data/extract_ts_features.py)
  - [tmgl/data/merge_data.py](tmgl/data/merge_data.py)
- **Frozen LLM text tower**
  - [tmgl/models/llm_encoder.py](tmgl/models/llm_encoder.py)
- **Bi-LSTM / temporal encoder**
  - [tmgl/models/ts_encoder.py](tmgl/models/ts_encoder.py)
- **Text-guided cross-modal attention and temporal aggregation**
  - [tmgl/models/fusion.py](tmgl/models/fusion.py)
  - [tmgl/models/predictor.py](tmgl/models/predictor.py)
- **Multi-view patient graph construction**
  - [tmgl/models/graph_builder.py](tmgl/models/graph_builder.py)
- **Graph learning and residual gated prediction**
  - [tmgl/models/gnn_models.py](tmgl/models/gnn_models.py)
- **End-to-end training loop**
  - [train.py](train.py)

## Repository layout

```text
TMGL/
├── README.md
├── requirements.txt
├── train.py
├── build_text_embedding_cache.py
├── configs/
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

## Expected data artifacts

Place processed data under:

- `data/processed/multimodal_dataset.pkl`
- optionally `cache/text_embeddings.pkl`

The original project used the following intermediate files during preprocessing:

- `cohort_data.csv`
- `text_features.csv`
- `ts_features.pkl`

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Step 1: prepare the multimodal dataset

The preprocessing scripts assume access to MIMIC-IV tables through PostgreSQL.

Set database environment variables if needed:

```bash
export MIMICIV_DB_USER=ubuntu
export MIMICIV_DB_PASS=your_password
export MIMICIV_DB_HOST=/var/run/postgresql
export MIMICIV_DB_PORT=5432
export MIMICIV_DB_NAME=mimiciv
```

Then run:

```bash
bash scripts/prepare_data.sh
```

This produces:

- `data/processed/cohort_data.csv`
- `data/processed/text_features.csv`
- `data/processed/ts_features.pkl`
- `data/processed/multimodal_dataset.pkl`

## Step 2: build cached text embeddings

```bash
bash scripts/build_cache.sh
```

By default this uses a local Qwen2.5-3B checkpoint at `models/Qwen2.5-3B`. You can override it with:

```bash
LLM_MODEL=/path/to/model bash scripts/build_cache.sh
```

## Step 3: train TMGL

```bash
bash scripts/train_tmgl.sh
```

For multi-GPU training:

```bash
NUM_GPUS=2 bash scripts/train_tmgl.sh
```

## Main training options

The default public release configuration corresponds to the TMGL paper setup:

- `--split_by subject`
- `--cross_modal_mode cross_attn`
- `--temporal_mode concat`
- `--classifier_mode gnn`
- `--graph_views text,ts,global`
- `--graph_layer_type gcn`
- `--ts_encoder_type lstm`
- `--ts_bidirectional`

See also:

- [configs/paper_train_args.txt](configs/paper_train_args.txt)

You can inspect all options with:

```bash
python train.py --help
```

## Notes

- The text encoder can run from raw text or from cached text embeddings.
- The code keeps support for several ablation choices that were used during experiments.
- The public layout here focuses on the core TMGL pipeline rather than the paper-analysis scripts used for visualization and supplementary experiments.
