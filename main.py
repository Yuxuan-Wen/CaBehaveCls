"""Entry point for the LOO frame-level behavior classification pipeline.

Example usage
-------------
    # Default LSTM, no roll test
    python main.py

    # Linear readout instead of LSTM
    python main.py --model linear

    # Negative control: circularly shift labels by 5000 frames
    python main.py --roll-test

    # Custom roll shift
    python main.py --roll-test --roll-shift 10000

    # Linear model with roll test
    python main.py --model linear --roll-test
"""
import argparse

import numpy as np
import torch

import config
from data_utils import (
    apply_roll_test,
    create_sequences,
    load_session,
)
from evaluate import evaluate_loo
from train import run_loo_training
from visualize import plot_label_comparison


def parse_args():
    p = argparse.ArgumentParser(description="LOO behavior classification from calcium traces.")
    p.add_argument('--model', choices=['lstm', 'linear'], default=config.DEFAULT_MODEL,
                   help="Which classifier head to use (default: %(default)s).")
    p.add_argument('--roll-test', action='store_true',
                   help="Run as negative control: circularly shift labels before training. "
                        "A valid pipeline should collapse to chance under this flag.")
    p.add_argument('--roll-shift', type=int, default=config.ROLL_SHIFT,
                   help="Frames to shift labels by when --roll-test is set "
                        "(default: %(default)s).")
    p.add_argument('--session', type=int, default=config.SESSION_INDEX,
                   help="Session index in manifest['sessions'] (default: %(default)s).")
    p.add_argument('--epochs', type=int, default=config.EPOCHS_PER_FOLD,
                   help="Training epochs per fold (default: %(default)s).")
    p.add_argument('--no-plot', action='store_true',
                   help="Skip the final label-comparison plot.")
    p.add_argument('--save-plot', type=str, default=None,
                   help="If given, save the label-comparison plot to this path.")
    return p.parse_args()


def main():
    args = parse_args()

    # ---- Load data ----
    X, y, le = load_session(config.DATA_DIR, args.session)
    n_features = X.shape[1]
    n_classes = len(le.classes_)
    print("Classes:", le.classes_)

    # ---- Optional negative-control roll test ----
    if args.roll_test:
        print(f"\n[NEGATIVE CONTROL] Applying np.roll with shift={args.roll_shift}")
        y = apply_roll_test(y, args.roll_shift)
    else:
        print("\n[Standard run] Using original labels (no roll test).")

    # ---- Build non-overlapping base sequences (overlap added per fold) ----
    X_seq, y_seq = create_sequences(X, y, config.SEQ_LEN)
    print("Base sequence shape:", X_seq.shape)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---- LOO training ----
    loo_all_preds, loo_all_true = run_loo_training(
        X_seq, y_seq, n_features, n_classes,
        model_name=args.model,
        seq_len=config.SEQ_LEN,
        stride=config.STRIDE,
        test_clip_frames=config.TEST_CLIP_FRAMES,
        buffer_frames=config.BUFFER_FRAMES,
        epochs_per_fold=args.epochs,
        batch_size=config.BATCH_SIZE,
        lr=config.LR,
        hidden_size=config.HIDDEN_SIZE,
        device=device,
    )

    # ---- Evaluation ----
    results = evaluate_loo(
        loo_all_preds, loo_all_true, le.classes_,
        n_permutations=config.N_PERMUTATIONS,
        n_perm_class=config.N_PERM_CLASS,
    )

    # ---- Visualization ----
    if not args.no_plot:
        tag = f"{args.model}" + ("  [ROLL TEST]" if args.roll_test else "")
        plot_label_comparison(
            results['loo_true_valid'],
            results['loo_preds_valid'],
            le.classes_,
            title=f"LOO Prediction vs Ground Truth  "
                  f"({tag}, Acc={results['accuracy']:.3f})",
            save_path=args.save_plot,
        )


if __name__ == '__main__':
    main()
