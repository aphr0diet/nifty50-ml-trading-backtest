import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def equity_curves(curves: dict, path, title):
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, eq in curves.items():
        ax.plot(eq.index, eq / eq.iloc[0], label=name, lw=1.2)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of Rs 1 (log)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def accuracy_by_year(pred, path):
    acc = (pred.target == pred.pred).groupby(pred.index.year).mean()
    up = pred.target.groupby(pred.index.year).mean()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(acc.index - 0.2, acc * 100, 0.4, label="model accuracy")
    ax.bar(up.index + 0.2, np.maximum(up, 1 - up) * 100, 0.4, label="majority-class baseline")
    ax.axhline(50, c="k", lw=0.8)
    ax.set_ylim(35, 75)
    ax.set_ylabel("%")
    ax.set_title("Out-of-sample directional accuracy by year")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def grid_heatmap(grid, path, value="sharpe"):
    m = grid.pivot(index="fast", columns="slow", values=value)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    im = ax.imshow(m.values, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns)
    ax.set_yticks(range(m.shape[0]), m.index)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if not np.isnan(m.values[i, j]):
                ax.text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xlabel("slow SMA")
    ax.set_ylabel("fast SMA")
    ax.set_title(f"In-sample {value} by window (selection set)")
    ax.grid(False)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def feature_importance(imp, path):
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(imp.index, imp.values)
    ax.set_title("Permutation importance (AUC drop, last test year)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
