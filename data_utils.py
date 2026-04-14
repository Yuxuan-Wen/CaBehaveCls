"""Data loading and sequence construction utilities."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_session(data_dir: Path, session_index: int):
    """Load a single session's calcium traces and social labels.

    Returns
    -------
    X : np.ndarray, shape (n_frames, n_neurons)
    y : np.ndarray, shape (n_frames,), integer-encoded labels
    le : fitted sklearn LabelEncoder
    """
    data_dir = Path(data_dir)
    with open(data_dir / 'manifest.json') as f:
        manifest = json.load(f)

    s_info = manifest['sessions'][session_index]
    print("Session info:", s_info)

    csv_path = data_dir / s_info['csv_file']
    df = pd.read_csv(csv_path)
    print(f"Loaded: {csv_path}")
    print(f"Shape:  {df.shape}")

    dff_cols = [c for c in df.columns if c.startswith('dF_F_roi')]
    X = df[dff_cols].values
    print(f"Ca shape: {X.shape}")

    if 'label_social' in df.columns:
        y_raw = df['label_social'].values
    else:
        sub_id_to_label = {
            int(k): v
            for k, v in manifest['label_maps']['social_cluster_to_label'].items()
        }
        cluster_ids = df['cluster_sub'].values
        y_raw = np.array(
            [sub_id_to_label.get(int(c), 'unlabeled') for c in cluster_ids]
        )

    print("Unique labels:", np.unique(y_raw))

    mask = y_raw != 'unlabeled'
    X = X[mask]
    y_raw = y_raw[mask]
    print(f"After filtering 'unlabeled': {X.shape}")

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    return X, y, le


def apply_roll_test(y: np.ndarray, shift: int) -> np.ndarray:
    """Circularly shift labels by ``shift`` frames (negative-control test).

    If the model is learning real neural-behavioral correspondence, accuracy
    should drop to chance level under a non-trivial shift.
    """
    y_rolled = np.roll(y, shift)
    same_ratio = np.mean(y_rolled == y)
    print(f"[roll test] shift={shift}  "
          f"frames unchanged={int(np.sum(y_rolled == y))}/{len(y)}  "
          f"ratio={same_ratio:.4f}")
    return y_rolled


def create_sequences(X, y, seq_len):
    """Non-overlapping sequence chunks (stride == seq_len)."""
    X_seq, y_seq = [], []
    for i in range(0, len(X) - seq_len + 1, seq_len):
        X_seq.append(X[i:i + seq_len])
        y_seq.append(y[i:i + seq_len])
    return np.array(X_seq), np.array(y_seq)


def create_sequences_overlap(X, y, seq_len, stride):
    """Overlapping sequence chunks for training-time augmentation."""
    X_seq, y_seq = [], []
    for i in range(0, len(X) - seq_len + 1, stride):
        X_seq.append(X[i:i + seq_len])
        y_seq.append(y[i:i + seq_len])
    return np.array(X_seq), np.array(y_seq)
