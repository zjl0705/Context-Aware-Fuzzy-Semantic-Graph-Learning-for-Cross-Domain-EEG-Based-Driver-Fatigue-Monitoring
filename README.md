# CFSG

PyTorch implementation of *Context-Aware Fuzzy Semantic Graph Learning for Cross-Subject and Cross-Scenario EEG-Based Driver Fatigue Monitoring*.

`model.py` defines CFSG and the FUAT objective. `train.py` implements the two-stage LOSO procedure in Algorithm 1.

## Run

With PyTorch installed (paper version 2.4.1), run from this directory:

```bash
python train.py /path/to/data
```

Place one folder per subject under `SEED-VLA/` (20 source subjects) and `SEED-VRW/` (12 target subjects after excluding the two awake-only subjects). Each folder contains two tensors saved with `torch.save`:

- `x.pt` — float32 EEG windows of shape `[N, 18, 750]` in recording order, with the same channel order across domains.
- `y.pt` — int64 labels of shape `[N]`, aligned with the windows. Awake = 0, fatigue = 1.

Use the paper’s preprocessing before running the script. Apply 0.5–40 Hz filtering and ICA, then downsample from 300 to 100 Hz with anti-aliasing. Split into non-overlapping 7.5 s windows and z-score each channel within each window. Average the 60 PERCLOS readings per window. Retain values below 0.45 as awake and values of at least 0.50 as fatigue.

## Evaluation

For each seed (0–4), Stage I trains on 16 source subjects for 500 epochs and retains the checkpoint with the highest validation accuracy on the other four. Each Stage II fold starts from this checkpoint and pairs labeled source training batches with unlabeled batches from the 11 remaining target subjects for 200 epochs. Both stages use Adam at 0.001 and 64 windows per domain per batch.

The final model evaluates the held-out subject in recording order, including the last partial batch. Context and graph edges are computed within each batch. The script reports accuracy, recall, precision and F1 as fractions, with fatigue as the positive class. It averages the 12 folds per seed, then reports the mean and sample standard deviation across seeds.

## Hyperparameters

The tables list the defaults in `model.py` and `train.py`. Model settings are defined in `CFSGConfig` and `SharedEEGEncoder`. Training options can be inspected with `python train.py --help`.

### Model architecture

| Component | Parameter | Default |
|---|---|---:|
| EEG encoder | Input channels | 18 |
| EEG encoder | Expanded feature channels | 108 |
| EEG encoder | Residual blocks | 2 |
| EEG encoder | Feature dimension (D) | 128 |
| Context-aware mechanism | Transformer layers | 2 |
| Context-aware mechanism | Attention heads per layer | 4 |
| Context-aware mechanism | Dropout probability | 0.1 |
| Fuzzy semantic rules | Number of rules (K) | 16 |
| Fuzzy semantic rules | Membership temperature (τ) | 0.5 |
| Dynamic rule graph | Neighbors selected per sample before symmetrization | 8 |
| Dynamic rule graph | Hidden dimension | 64 |

### Training and adaptation

| Parameter | Default | Applies to |
|---|---|---|
| Optimizer | Adam | Both stages |
| Learning rate (`--lr`) | 0.001, constant | Both stages |
| Batch size (`--batch-size`) | 64 windows per domain | Both stages and evaluation |
| Random seeds (`--seeds`) | 0, 1, 2, 3, 4 | Full LOSO runs |
| Source training epochs (`--epochs1`) | 500 | Stage I |
| Adaptation epochs (`--epochs2`) | 200 | Stage II |
| Semantic alignment weight (`lambda_alignment`) | 0.1 | Stage II |
| Target rule entropy weight (`lambda_entropy`) | 0.05 | Stage II |
| Rule offset regularization weight (`lambda_rule`) | 0.01 | Stage II |
| Minimum source sample weight (`minimum_source_weight`) | 0.05 | Stage II |

Stage I minimizes source classification cross-entropy. Stage II uses the FUAT objective, which combines weighted source classification with semantic alignment, target rule entropy minimization, and rule offset regularization. Stage II uses the final checkpoint without early stopping or target-label-based model selection.

## Data Availability

Researchers can request access to SEED-VLA and SEED-VRW from the official dataset providers, subject to their respective access procedures and data use agreements. This repository does not redistribute raw EEG recordings, preprocessed windows, labels, or participant-specific information. After obtaining access, follow the preprocessing and file organization instructions in the [Run](#run) section to prepare the data locally.
