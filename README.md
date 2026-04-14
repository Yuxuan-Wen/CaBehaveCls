# LOO Frame-Level Behavior Classification from Calcium Imaging

**leave-one-out (LOO) cross-validation** scheme with buffer zones between the
train and test clips to prevent temporal leakage.

1. **Model choice** (`--model {lstm,linear}`) — switch between a temporal LSTM
   and a per-frame linear readout without touching code.
2. **Roll test** (`--roll-test`) — optional negative-control experiment that
   circularly shifts the labels by `np.roll` before training. A valid pipeline
   should collapse to chance level when this flag is on.

## Project layout

```
loo_cls_project/
├── README.md
├── requirements.txt
├── config.py          # paths & hyperparameters
├── data_utils.py      # data loading, sequence creation, roll test
├── models.py          # LSTMClassifier, LinearClassifier, CaDataset, build_model
├── train.py           # LOO training loop with buffer zones
├── evaluate.py        # metrics, dummy baselines, permutation tests
├── visualize.py       # true-vs-predicted label strip plot
└── main.py            # CLI entry point
```

## Installation

```bash
pip install -r requirements.txt
```

The code was developed against PyTorch with optional CUDA. The DCC cluster
environment used for the original notebook works out of the box.

## Data

It reads `manifest.json`, picks `sessions[SESSION_INDEX]` (default 6 for MC), and
loads the corresponding per-frame CSV. Features are all columns matching
`dF_F_roi*`; labels come from `label_social` (or are reconstructed from
`cluster_sub` via `manifest['label_maps']['social_cluster_to_label']`). Frames
labeled `unlabeled` are dropped.

To use a different session, pass `--session N` on the CLI or edit
`SESSION_INDEX` in `config.py`.

## Usage

### Default run (LSTM, real labels)

```bash
python main.py
```

### Linear readout instead of LSTM

```bash
python main.py --model linear
```

This replaces the LSTM with a per-frame linear projection, which serves as a
useful sanity check: it tells you how much of the signal is already decodable
without temporal context.

### Roll-test negative control

```bash
python main.py --roll-test
```

Labels are shifted by `config.ROLL_SHIFT` frames (default 5000) via `np.roll`
before any sequence construction or training. Expected behavior:

- **Real labels** → accuracy well above chance, small permutation p-value.
- **Rolled labels** → accuracy should drop roughly to chance; if it does not,
  there is leakage somewhere in the pipeline (e.g. insufficient buffer,
  normalization computed across folds, etc.).

Custom shift:

```bash
python main.py --roll-test --roll-shift 10000
```

### Combining flags

```bash
# Linear model under the roll-test negative control
python main.py --model linear --roll-test

# Quick run with fewer epochs
python main.py --model lstm --epochs 3

# Save the final comparison plot instead of showing it
python main.py --save-plot loo_label_comparison.png
```

Full CLI:

```
--model {lstm,linear}    Classifier head (default: lstm)
--roll-test              Enable np.roll negative control
--roll-shift INT         Shift in frames for --roll-test (default: 5000)
--session INT            Session index in manifest (default: 6)
--epochs INT             Epochs per LOO fold (default: 10)
--no-plot                Skip the final plot
--save-plot PATH         Save the final plot to this path
```

## Notes

- The base sequences are non-overlapping so that each frame is assigned to
  exactly one test fold; the overlap (`STRIDE = 10`) is applied only to the
  training set of each fold as data augmentation.
- Gradients flow through every time step (many-to-many), and the loss is the
  mean cross-entropy over all frames in all sequences.
- The `linear` model has no temporal context by construction; comparing it to
  the LSTM isolates the contribution of temporal dynamics.
