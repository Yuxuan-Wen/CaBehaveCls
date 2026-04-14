"""Evaluation: overall accuracy, chance-level baselines, permutation tests."""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)


def evaluate_loo(loo_all_preds, loo_all_true, class_names,
                 n_permutations=200, n_perm_class=200):
    """Print overall LOO results and run permutation tests.

    Returns
    -------
    results : dict
        Contains 'accuracy', 'p_value', and the valid-masked arrays.
    """
    valid_mask = loo_all_preds != -1
    loo_preds_valid = loo_all_preds[valid_mask]
    loo_true_valid = loo_all_true[valid_mask]
    n_classes = len(class_names)

    print("\n" + "=" * 50)
    print("LOO Results (entire recording)")
    print("=" * 50)
    model_acc = accuracy_score(loo_true_valid, loo_preds_valid)
    print(f"Accuracy: {model_acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(
        loo_true_valid, loo_preds_valid, target_names=class_names
    ))

    print("\n" + "=" * 50)
    print("Chance-Level (Negative Control)")
    print("=" * 50)

    dummy = DummyClassifier(strategy='stratified', random_state=42)
    dummy.fit(loo_true_valid.reshape(-1, 1), loo_true_valid)
    dummy_preds = dummy.predict(loo_true_valid.reshape(-1, 1))
    print(f"\n[DummyClassifier - stratified]     "
          f"Chance Accuracy: {accuracy_score(loo_true_valid, dummy_preds):.4f}")

    dummy_mf = DummyClassifier(strategy='most_frequent')
    dummy_mf.fit(loo_true_valid.reshape(-1, 1), loo_true_valid)
    dummy_mf_preds = dummy_mf.predict(loo_true_valid.reshape(-1, 1))
    print(f"[DummyClassifier - most_frequent]  "
          f"Chance Accuracy: {accuracy_score(loo_true_valid, dummy_mf_preds):.4f}")

    # --- Permutation test (overall) ---
    perm_accs = []
    rng = np.random.default_rng(42)
    for _ in range(n_permutations):
        y_shuffled = rng.permutation(loo_true_valid)
        perm_accs.append(accuracy_score(y_shuffled, loo_preds_valid))
    perm_accs = np.array(perm_accs)

    print(f"\n[Permutation Test × {n_permutations}]")
    print(f"  Chance mean ± std: {perm_accs.mean():.4f} ± {perm_accs.std():.4f}")
    print(f"  Chance 95th pct:   {np.percentile(perm_accs, 95):.4f}")

    p_value = float(np.mean(perm_accs >= model_acc))
    print(f"\n  Your LOO model accuracy: {model_acc:.4f}")
    print(f"  p-value (permutation):   {p_value:.4f}")
    print(f"  ({'p < 0.05' if p_value < 0.05 else 'p >= 0.05'})")

    print("\n[Label distribution in test predictions]")
    unique, counts = np.unique(loo_true_valid, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Class '{class_names[u]}': {c} frames "
              f"({100*c/len(loo_true_valid):.1f}%)")

    # --- Per-class permutation ---
    print("\n" + "=" * 50)
    print("Chance-Level Per-Class Metrics (Permutation)")
    print("=" * 50)

    perm_precision = np.zeros((n_perm_class, n_classes))
    perm_recall = np.zeros((n_perm_class, n_classes))
    perm_f1 = np.zeros((n_perm_class, n_classes))

    rng_class = np.random.default_rng(0)
    for i in range(n_perm_class):
        y_shuffled = rng_class.permutation(loo_true_valid)
        p, r, f, _ = precision_recall_fscore_support(
            y_shuffled, loo_preds_valid,
            labels=np.arange(n_classes), zero_division=0,
        )
        perm_precision[i] = p
        perm_recall[i] = r
        perm_f1[i] = f

    real_p, real_r, real_f, _ = precision_recall_fscore_support(
        loo_true_valid, loo_preds_valid,
        labels=np.arange(n_classes), zero_division=0,
    )

    print(f"\n{'Class':<20} {'Real P':>7} {'Chance P (mean±std)':>22} "
          f"{'Real R':>7} {'Chance R (mean±std)':>22} "
          f"{'Real F1':>8} {'Chance F1 (mean±std)':>23} {'p-val (F1)':>11}")
    print("-" * 130)
    for c in range(n_classes):
        p_val_f1 = float(np.mean(perm_f1[:, c] >= real_f[c]))
        marker = '*' if p_val_f1 < 0.05 else ''
        print(
            f"{class_names[c]:<20} "
            f"{real_p[c]:>7.4f} "
            f"{perm_precision[:, c].mean():>10.4f} ± {perm_precision[:, c].std():<9.4f} "
            f"{real_r[c]:>7.4f} "
            f"{perm_recall[:, c].mean():>10.4f} ± {perm_recall[:, c].std():<9.4f} "
            f"{real_f[c]:>8.4f} "
            f"{perm_f1[:, c].mean():>11.4f} ± {perm_f1[:, c].std():<9.4f} "
            f"{p_val_f1:>11.4f} {marker}"
        )

    return {
        'accuracy': model_acc,
        'p_value': p_value,
        'loo_preds_valid': loo_preds_valid,
        'loo_true_valid': loo_true_valid,
    }
