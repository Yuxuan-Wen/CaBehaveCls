"""Leave-one-out cross-validation training loop."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from data_utils import create_sequences_overlap
from models import CaDataset, build_model


def run_loo_training(
    X_seq,
    y_seq,
    n_features,
    n_classes,
    *,
    model_name: str,
    seq_len: int,
    stride: int,
    test_clip_frames: int,
    buffer_frames: int,
    epochs_per_fold: int,
    batch_size: int,
    lr: float,
    hidden_size: int,
    device: torch.device,
):
    """Run LOO CV over non-overlapping test clips with buffer zones.

    Returns
    -------
    loo_all_preds, loo_all_true : np.ndarray of length (n_total_seqs * seq_len)
        Frame-level predictions and ground truth. Entries that were never
        tested (edge cases) remain as -1.
    """
    n_total_seqs = len(X_seq)
    test_clip_seqs = test_clip_frames // seq_len
    buffer_seqs = buffer_frames // seq_len

    fold_starts = list(range(0, n_total_seqs, test_clip_seqs))
    print(f"\nTotal sequences: {n_total_seqs}")
    print(f"Number of LOO folds: {len(fold_starts)}")
    print(f"Test clip size: {test_clip_seqs} seqs ({test_clip_frames} frames)")
    print(f"Buffer size:    {buffer_seqs} seqs ({buffer_frames} frames) per side")
    print(f"Model: {model_name}\n")

    loo_all_preds = np.full(n_total_seqs * seq_len, -1, dtype=int)
    loo_all_true = np.full(n_total_seqs * seq_len, -1, dtype=int)

    for fold_i, test_start in enumerate(fold_starts):
        test_end = min(test_start + test_clip_seqs, n_total_seqs)

        buffer_start = max(0, test_start - buffer_seqs)
        buffer_end = min(n_total_seqs, test_end + buffer_seqs)
        exclude_set = set(range(buffer_start, buffer_end))

        test_idx = list(range(test_start, test_end))
        train_idx = [i for i in range(n_total_seqs) if i not in exclude_set]

        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        X_test_f = X_seq[test_idx]
        y_test_f = y_seq[test_idx]

        # Rebuild overlapping train sequences *after* excluding test + buffer
        # so that no frame from the test window leaks into training.
        X_train_frames = X_seq[train_idx].reshape(-1, n_features)
        y_train_frames = y_seq[train_idx].reshape(-1)
        X_train_f, y_train_f = create_sequences_overlap(
            X_train_frames, y_train_frames, seq_len, stride
        )
        print(f"  [Fold {fold_i+1}] Train seqs: {len(train_idx)} "
              f"→ {len(X_train_f)} (overlap ×{len(X_train_f)//max(1,len(train_idx))})")

        scaler = StandardScaler()
        X_train_2d = scaler.fit_transform(X_train_f.reshape(-1, n_features))
        X_test_2d = scaler.transform(X_test_f.reshape(-1, n_features))
        X_train_f = X_train_2d.reshape(X_train_f.shape)
        X_test_f = X_test_2d.reshape(X_test_f.shape)

        train_loader = DataLoader(
            CaDataset(X_train_f, y_train_f),
            batch_size=batch_size, shuffle=True
        )
        test_loader = DataLoader(
            CaDataset(X_test_f, y_test_f),
            batch_size=batch_size
        )

        model = build_model(model_name, n_features, n_classes, hidden_size).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        # --- Train ---
        model.train()
        for epoch in range(epochs_per_fold):
            epoch_preds, epoch_true, epoch_losses = [], [], []
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                out = model(xb)
                loss = criterion(out.reshape(-1, n_classes), yb.reshape(-1))
                loss.backward()
                optimizer.step()

                epoch_losses.append(loss.item())
                epoch_preds.extend(
                    torch.argmax(out, dim=-1).detach().cpu().numpy().reshape(-1)
                )
                epoch_true.extend(yb.cpu().numpy().reshape(-1))

            train_acc = accuracy_score(epoch_true, epoch_preds)
            avg_loss = float(np.mean(epoch_losses))
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}/{epochs_per_fold} "
                      f"| Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f}")

        # --- Test ---
        model.eval()
        fold_preds, fold_true = [], []
        with torch.no_grad():
            for batch_local_i, (xb, yb) in enumerate(test_loader):
                xb = xb.to(device)
                preds = torch.argmax(model(xb), dim=2).cpu().numpy()
                trues = yb.numpy()

                fold_preds.extend(preds.reshape(-1))
                fold_true.extend(trues.reshape(-1))

                for local_seq_i in range(len(preds)):
                    global_seq_i = test_start + batch_local_i * batch_size + local_seq_i
                    if global_seq_i >= n_total_seqs:
                        break
                    frame_start = global_seq_i * seq_len
                    frame_end = frame_start + seq_len
                    loo_all_preds[frame_start:frame_end] = preds[local_seq_i]
                    loo_all_true[frame_start:frame_end] = trues[local_seq_i]

        fold_acc = accuracy_score(fold_true, fold_preds)
        print(f"Fold {fold_i+1}/{len(fold_starts)} "
              f"| test seqs [{test_start}:{test_end}] "
              f"| Train Acc: {train_acc:.4f} "
              f"| Test Acc: {fold_acc:.4f} "
              f"| Gap: {train_acc - fold_acc:+.4f}")

    return loo_all_preds, loo_all_true
