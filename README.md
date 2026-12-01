# CACL-Mamba

**Manuscript:** *CACL-Mamba: A Multimodal Depression Detection Framework Based on Cross-Modal Alignment and Contrastive Learning*

## Overview

CACL-Mamba performs binary depression detection from LMVD audio and visual feature sequences. The model projects both modalities to a common width, applies residual Mamba temporal encoders, models their interaction, and fuses the streams with adaptive modality attention. The training objective combines binary cross-entropy, global supervised contrastive learning, and bidirectional cross-modal alignment.

This repository contains source code only. Dataset files, trained weights, and experiment outputs are excluded.

## Repository structure

```text
CACL-Mamba-github/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── main.py                         # training, validation, and evaluation
├── project_config.py               # configuration and path resolution
├── process_lmvd_visual_features.py # optional visual CSV preprocessing
├── config/config.yaml              # experiment defaults and dataset root
├── datasets/
│   ├── __init__.py
│   ├── lmvd.py                     # LMVD loader and original folds
│   ├── README.md
│   └── lmvd/                       # data placement
└── models/
    ├── __init__.py
    ├── caclmamba.py                # CACLMamba model
    ├── base.py
    └── contrastive_loss.py
```

## Requirements

The complete training and evaluation run was verified with Python 3.10, PyTorch 2.1.1 with CUDA 11.8 support, NumPy 1.26.2, SpeechBrain 1.0.2, and `mamba-ssm` 1.2.0.post1. Install a PyTorch and `causal-conv1d` build compatible with your CUDA runtime, then install the packages from `requirements.txt`. The preprocessing script additionally requires pandas and scikit-learn. Fresh installation has not been verified on every platform.

```bash
python -m pip install -r requirements.txt
```

## Dataset preparation

Obtain LMVD from the [dataset authors' public release](https://github.com/helang818/LMVD), subject to its terms. The default root in `config/config.yaml` is `datasets/lmvd`. The loader requires:

```text
datasets/lmvd/
├── labels.csv
├── Audio_feature/<sample_id>.npy
└── Visual_feature/<sample_id>_visual.npy
```

To use data elsewhere, pass `--dataset_root /your/LMVD/directory` or set `CACLMAMBA_DATASET_ROOT`. Precedence is command line, then environment variable, then `config.yaml`. Relative paths are resolved from the repository root, independently of the shell's working directory. The same rule applies to `--save_dir`, `--load_model_path`, and the preprocessing paths.

If the download includes the OpenFace-style source CSV files, the optional preprocessing command is:

```bash
python process_lmvd_visual_features.py
```

It reads `<dataset_root>/Video_feature/*.csv` and writes `<dataset_root>/Visual_feature/*_visual.npy`. It does not generate audio features or labels. The script accepts `--dataset_root`, `--input_dir`, and `--output_dir` overrides.

## Training

After preparing data and a working CUDA environment, run one training seed with the formal defaults (80 epochs, batch size 16, learning rate `1e-4`, Adam with weight decay `1e-3`, and `ReduceLROnPlateau`):

```bash
python main.py --train --model_name caclmamba
```

Use `--gpu 0` and `--device cuda` to override the configured device selection. `--dataset_root` and `--save_dir` override their configured paths. The script prints training, validation, and test metrics for each epoch and writes `metrics.csv` locally. It saves the best checkpoint by validation F1 at `results/lmvd_caclmamba/<run_name>/<epoch>_best.pt` and final metrics at `results/lmvd_caclmamba_<run_name>_best_val.txt`.

The preserved loop evaluates the test split at every epoch, while checkpoint selection uses validation F1. Review that existing protocol before using its scores for a strict final-only test report.

`main.py` always passes the 128-audio/465-visual dimensions from `config.yaml` to `CACLMamba`. The class constructor retains older generic defaults; direct instantiation should also pass the LMVD dimensions explicitly.

## Evaluation

After training, select the checkpoint you want to evaluate. This command selects the most recently saved best checkpoint:

```bash
CHECKPOINT=$(python -c 'from pathlib import Path; print(max(Path("results/lmvd_caclmamba").rglob("*_best.pt"), key=lambda p: p.stat().st_mtime))')
python main.py --test --model_name caclmamba --load_model_path "$CHECKPOINT"
```

Evaluation prints accuracy, precision, recall, F1, and loss without retraining. `--test` requires a checkpoint path. Set `CHECKPOINT` explicitly to select a particular run.

## Citation

Please replace the placeholder with the final bibliographic information before publication:

```bibtex
@misc{caclmamba,
  title = {CACL-Mamba: A Multimodal Depression Detection Framework Based on Cross-Modal Alignment and Contrastive Learning},
  note = {}
}
```

The Apache-2.0 license file is retained. Verify any upstream attribution obligations before publication.
