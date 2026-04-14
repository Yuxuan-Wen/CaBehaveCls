"""Visualization utilities."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm


def plot_label_comparison(y_true, y_pred, class_names, save_path=None,
                          title="True vs Predicted Labels", figsize=(16, 3)):
    """Plot true vs predicted label tracks as two stacked color strips."""
    n_classes = len(class_names)
    base_cmap = plt.get_cmap('tab20' if n_classes > 10 else 'tab10')
    colors = [base_cmap(i % base_cmap.N) for i in range(n_classes)]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, n_classes + 0.5, 1), cmap.N)

    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    for ax, data, name in zip(axes, [y_true, y_pred], ['True', 'Predicted']):
        ax.imshow(data[np.newaxis, :], aspect='auto', cmap=cmap, norm=norm,
                  interpolation='nearest')
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=11)

    axes[-1].set_xlabel('Frame')
    axes[0].set_title(title)

    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[i]) for i in range(n_classes)]
    fig.legend(handles, class_names, loc='center right',
               bbox_to_anchor=(1.12, 0.5), frameon=False, fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure → {save_path}")
    plt.show()
