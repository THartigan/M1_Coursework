from __future__ import annotations

from typing import Any, Sequence
from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from sklearn.metrics import roc_curve, auc

from model.models import FCModel
from train.training import EvalImbalanced

"""
Plotting functions for visualising the model evaluation results.
These functions were all developed with significant assistance from GPT-5.1-Codex-Max.
"""

def _to_numpy(array: torch.Tensor | np.ndarray) -> np.ndarray:
    """
    Convert a torch.Tensor or numpy array to a detached numpy array.
    """
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def _compute_per_class_stats(confusion_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Given a confusion matrix (true labels as rows, predicted labels as columns),
    compute per-class accuracy and false positive rate (one-vs-rest framing).
    """
    total = confusion_matrix.sum()
    tp = np.diag(confusion_matrix)
    fp = confusion_matrix.sum(axis=0) - tp
    fn = confusion_matrix.sum(axis=1) - tp
    tn = total - (tp + fp + fn)

    per_class_accuracy = (tp + tn) / np.maximum(total, 1)
    per_class_fpr = fp / np.maximum(fp + tn, 1e-8)

    return per_class_accuracy, per_class_fpr


def plot_per_class_metrics(ax: Axes,
                           eval_metrics: EvalImbalanced,
                           class_names: Sequence[str] | None = None,
                           title: str | None = None,
                           x_label: str | None = None,
                           show_values: bool = False) -> Axes:
    """
    Plot per-class precision, recall, F1, accuracy, and FPR on a grouped bar chart.

    Args:
        ax (Axes): Matplotlib axis to draw on.
        eval_metrics (EvalImbalanced): Evaluation results for a model.
        class_names (Sequence[str] | None): Optional class labels; defaults to 0..N-1.
        title (str | None): Optional title to override the default.
        x_label (str | None): Optional x-axis label; defaults to "Classes".
        show_values (bool): If True, annotate each bar with its value.

    Returns:
        Axes: The axis that was drawn on (useful for chaining).
    """
    precision = np.nan_to_num(_to_numpy(eval_metrics.per_class_precision))
    recall = np.nan_to_num(_to_numpy(eval_metrics.per_class_recall))
    f1 = np.nan_to_num(_to_numpy(eval_metrics.per_class_f1))
    cm = _to_numpy(eval_metrics.confusion_matrix)

    acc, fpr = _compute_per_class_stats(cm)

    class_labels = list(class_names) if class_names is not None else [str(i) for i in range(len(precision))]
    if len(class_labels) != len(precision):
        raise ValueError("Length of class_names must match number of classes in eval_metrics.")

    metrics = {
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Accuracy": acc,
        "FPR": np.clip(fpr, 0, 1),
    }

    x = np.arange(len(class_labels))
    width = 0.15
    palette = ["#4878d0", "#d65f5f", "#6acc64", "#ee854a", "#b47cc7"]

    for idx, (name, values) in enumerate(metrics.items()):
        offset = (idx - (len(metrics) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            label=name,
            color=palette[idx % len(palette)],
            edgecolor="white",
            linewidth=0.7,
        )
        if show_values:
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.01,
                    f"{height:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(class_labels)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(x_label if x_label is not None else "Classes")
    ax.set_ylabel("Score")
    ax.set_title(title if title is not None else "Per-class metrics", pad=12, weight="bold")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(frameon=False,
              ncol=len(metrics),
              loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    ax.margins(x=0.05)
    return ax


def _extract_loss_histories(checkpoint_path: str | Path) -> tuple[list[float], list[float], dict, dict]:
    """
    Load train/validation loss histories saved in the checkpoint's `extra` field.
    """
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    extra = checkpoint.get("extra", {}) or {}
    if extra is None:
        raise ValueError("Checkpoint does not contain an 'extra' field with loss histories.")

    train_losses = extra.get("train_loss_history")
    val_losses = extra.get("val_loss_history")
    if train_losses is None or val_losses is None:
        raise ValueError("Loss histories not found in checkpoint 'extra' field.")

    return list(train_losses), list(val_losses), checkpoint, extra


def plot_loss_curves(ax: Axes,
                     checkpoint_path: str | Path,
                     title: str | None = None,
                     show_best_epoch: bool = False,
                     show_f1: bool = False) -> Axes:
    """
    Plot training and validation loss curves from a saved checkpoint.

    Args:
        ax (Axes): Matplotlib axis to draw on.
        checkpoint_path (str | Path): Path to the saved model checkpoint containing loss history in `extra`.
        title (str | None): Optional title override.
        show_best_epoch (bool): If True, mark the best epoch based on macro F1 stored in the checkpoint.
        show_f1 (bool): If True, overlay training/validation macro F1 (requires histories in checkpoint extra).

    Returns:
        Axes: The axis that was drawn on.
    """
    train_losses, val_losses, checkpoint, extra = _extract_loss_histories(checkpoint_path)
    best_epoch = None
    if show_best_epoch and "best_full_metrics" in extra and "epoch" in checkpoint:
        best_epoch = checkpoint["epoch"] + 1  # stored as zero-based in checkpoint.step
    elif show_best_epoch and "best_epoch" in extra:
        best_epoch = extra["best_epoch"]

    epochs_train = np.arange(1, len(train_losses) + 1)
    epochs_val = np.arange(1, len(val_losses) + 1)

    ax.plot(epochs_train, train_losses, label="Train loss", color="#4878d0", linewidth=2)
    ax.plot(epochs_val, val_losses, label="Validation loss", color="#d65f5f", linewidth=2)

    if show_best_epoch and best_epoch is not None:
        ax.axvline(best_epoch, color="#6acc64", linestyle="--", linewidth=1.5, label=f"Best epoch ({best_epoch})")

    f1_handles = []
    if show_f1:
        train_f1 = extra.get("train_macro_f1_history")
        val_f1 = extra.get("val_macro_f1_history")
        if train_f1 is None and val_f1 is None:
            raise ValueError("F1 histories not found in checkpoint 'extra' field.")
        ax2 = ax.twinx()
        if train_f1 is not None:
            h = ax2.plot(np.arange(1, len(train_f1) + 1), train_f1,
                         label="Train macro F1", color="#1f9e89", linewidth=2, linestyle="-.")
            f1_handles.extend(h)
        if val_f1 is not None:
            h = ax2.plot(np.arange(1, len(val_f1) + 1), val_f1,
                         label="Validation macro F1", color="#8c2d04", linewidth=2, linestyle="-.")
            f1_handles.extend(h)
        ax2.set_ylabel("Macro F1")
        ax2.set_ylim(0, 1.05)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title if title is not None else "Training vs validation loss", pad=12, weight="bold")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    loss_handles, loss_labels = ax.get_legend_handles_labels()
    if show_f1:
        f1_labels = [h.get_label() for h in f1_handles]
        ax.legend(loss_handles + f1_handles,
                  loss_labels + f1_labels,
                  frameon=False,
                  loc="upper center",
                  bbox_to_anchor=(0.5, -0.2),
                  ncol=max(1, len(loss_handles + f1_handles)))
    else:
        ax.legend(frameon=False, ncol=max(1, len(loss_handles)))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.margins(x=0.05)
    return ax


def plot_overall_metrics_table(ax: Axes,
                               eval_metrics: EvalImbalanced | Sequence[EvalImbalanced],
                               headers: Sequence[str] | None = None) -> Axes:
    """
    Render a table of overall metrics (accuracy, balanced accuracy / average sensitivity, macro F1).
    Supports one or two EvalImbalanced instances (displayed as columns).

    Args:
        ax (Axes): Matplotlib axis to draw on.
        eval_metrics (EvalImbalanced | Sequence[EvalImbalanced]): Evaluation results.
        headers (Sequence[str] | None): Optional column headers; sensible defaults used otherwise.

    Returns:
        Axes: The axis that was drawn on.
    """
    eval_list = list(eval_metrics) if isinstance(eval_metrics, Sequence) and not isinstance(eval_metrics, EvalImbalanced) else [eval_metrics]  # type: ignore[arg-type]
    if not (1 <= len(eval_list) <= 2):
        raise ValueError("Provide one or two EvalImbalanced objects to display in the table.")

    col_labels = list(headers) if headers is not None else [f"Run {i+1}" for i in range(len(eval_list))]
    if len(col_labels) != len(eval_list):
        raise ValueError("Length of headers must match the number of EvalImbalanced objects.")

    rows = ["Accuracy", "Average Sensitivity", "Macro F1"]
    cell_text = []
    for row in rows:
        row_values = []
        for metrics in eval_list:
            if row == "Accuracy":
                value = metrics.accuracy
            elif row == "Average Sensitivity":
                value = metrics.balanced_accuracy
            elif row == "Macro F1":
                value = metrics.macro_f1
            else:
                raise ValueError(f"Unexpected row label {row}")
            row_values.append(f"{value:.3f}")
        cell_text.append(row_values)

    ax.axis("off")
    table = ax.table(cellText=cell_text,
                     rowLabels=rows,
                     colLabels=col_labels,
                     loc="center",
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.1, 1.5)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if row == 0:
            cell.set_facecolor("#f5f5f5")
            cell.set_text_props(weight="bold")
        if col == -1:
            cell.set_facecolor("#f5f5f5")
            cell.set_text_props(weight="bold")

    ax.set_title("Overall metrics", pad=12, weight="bold")
    return ax


def plot_confusion_matrix(ax: Axes,
                          eval_metrics: EvalImbalanced,
                          class_names: Sequence[str] | None = None,
                          normalize: bool = False,
                          cmap: str = "Blues",
                          title: str | None = None) -> Axes:
    """
    Visualize the confusion matrix with clear orientation (rows=true, cols=predicted).

    Args:
        ax (Axes): Matplotlib axis to draw on.
        eval_metrics (EvalImbalanced): Evaluation results containing a confusion matrix.
        class_names (Sequence[str] | None): Optional class labels; defaults to 0..N-1.
        normalize (bool): If True, normalizes rows to probabilities.
        cmap (str): Matplotlib colormap to use.
        title (str | None): Optional title override.

    Returns:
        Axes: The axis that was drawn on.
    """
    cm = _to_numpy(eval_metrics.confusion_matrix)
    class_labels = list(class_names) if class_names is not None else [str(i) for i in range(cm.shape[0])]
    if cm.shape[0] != cm.shape[1]:
        raise ValueError("Confusion matrix must be square.")

    if len(class_labels) != cm.shape[0]:
        raise ValueError("Length of class_names must match confusion matrix dimensions.")

    if normalize:
        cm_display = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    else:
        cm_display = cm

    im = ax.imshow(cm_display, interpolation="nearest", cmap=cmap)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="Proportion" if normalize else "Count")

    ax.set_xticks(np.arange(len(class_labels)))
    ax.set_yticks(np.arange(len(class_labels)))
    ax.set_xticklabels(class_labels)
    ax.set_yticklabels(class_labels)

    ax.set_ylabel("True labels (rows)")
    ax.set_xlabel("Predicted labels (columns)")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm_display[i, j]
            text = f"{value:.2f}" if normalize else f"{int(value)}"
            ax.text(j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color="white" if im.norm(value) > 0.5 else "#1a1a1a")

    ax.set_title(title if title is not None else "Confusion matrix", pad=12, weight="bold")
    ax.set_ylim(len(class_labels) - 0.5, -0.5)
    ax.grid(False)

    # Explicit cues about orientation.
    ax.annotate("true →",
                xy=(-0.75, len(class_labels) - 0.5),
                xytext=(-1.75, len(class_labels) - 0.5),
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="->", color="#444"))
    ax.annotate("predicted ↓",
                xy=(len(class_labels) - 0.5, -0.75),
                xytext=(len(class_labels) - 0.5, -1.5),
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="->", color="#444"))

    return ax


def plot_roc_curves(ax: Axes,
                    eval_metrics: EvalImbalanced,
                    class_names: Sequence[str] | None = None,
                    title: str | None = None,
                    show_inset: bool = False,
                    inset_fpr_max: float = 0.4,
                    inset_tpr_min: float = 0.8) -> Axes:
    """
    Plot one-vs-rest ROC curves for each class using stored probabilities/labels.

    Args:
        ax (Axes): Matplotlib axis to draw on.
        eval_metrics (EvalImbalanced): Evaluation results containing `all_probs` and `all_labels`.
        class_names (Sequence[str] | None): Optional class labels; defaults to 0..N-1.
        title (str | None): Optional title override.
        show_inset (bool): If True, add a zoomed inset on the top-left of the ROC.
        inset_fpr_max (float): FPR upper bound for the inset x-axis.
        inset_tpr_min (float): TPR lower bound for the inset y-axis (upper bound fixed at 1.0).

    Returns:
        Axes: The axis that was drawn on.
    """
    if eval_metrics.all_probs is None or eval_metrics.all_labels is None:
        raise ValueError("EvalImbalanced must include `all_probs` and `all_labels` to plot ROC curves.")

    y_true = _to_numpy(eval_metrics.all_labels).astype(int)
    y_score = _to_numpy(eval_metrics.all_probs)

    n_classes = y_score.shape[1]
    labels = list(class_names) if class_names is not None else [str(i) for i in range(n_classes)]
    if len(labels) != n_classes:
        raise ValueError("Length of class_names must match number of classes.")

    cmap = plt.cm.get_cmap("tab10")

    roc_data: list[tuple[np.ndarray, np.ndarray, float]] = []
    for idx in range(n_classes):
        fpr, tpr, _ = roc_curve((y_true == idx).astype(int), y_score[:, idx])
        roc_auc = auc(fpr, tpr)
        roc_data.append((fpr, tpr, idx))
        ax.plot(fpr,
                tpr,
                label=f"{labels[idx]} (AUC={roc_auc:.3f})",
                color=cmap(idx % cmap.N),
                linewidth=2)

    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1, label="Chance")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title if title is not None else "ROC curves", pad=12, weight="bold")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(frameon=False,
              ncol=1,
              bbox_to_anchor=(1.02, 0.5),
              loc="center left",
              borderaxespad=0.5)

    if show_inset:
        inset_ax = inset_axes(ax, width="40%", height="40%", loc="lower right", borderpad=1.4)
        for fpr, tpr, idx in roc_data:
            inset_ax.plot(fpr,
                          tpr,
                          color=cmap(idx % cmap.N),
                          linewidth=1.5)
        inset_ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
        inset_ax.set_xlim(0, inset_fpr_max)
        inset_ax.set_ylim(inset_tpr_min, 1.0)
        inset_ax.set_xticks([0, inset_fpr_max])
        inset_ax.set_yticks([inset_tpr_min, 1.0])
        inset_ax.tick_params(labelsize=8)
        inset_ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    return ax


def plot_embedding_scatter(ax: Axes,
                           embeddings: torch.Tensor | np.ndarray,
                           labels: torch.Tensor | np.ndarray,
                           class_names: Sequence[str] | None = None,
                           title: str | None = None,
                           limit: float | None = None,
                           x_label: str | None = None,
                           y_label: str | None = None,
                           cmap_name: str = "tab10",
                           scatter_kwargs: dict[str, Any] | None = None) -> Axes:
    """
    Common 2D scatter plot for embeddings coloured by class.
    Used by t-SNE and latent-space visualisations to keep styling consistent.
    """
    emb_np = _to_numpy(embeddings)
    if emb_np.shape[1] != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {emb_np.shape}")

    labels_np = _to_numpy(labels) if isinstance(labels, torch.Tensor) else np.asarray(labels)
    if emb_np.shape[0] != labels_np.shape[0]:
        raise ValueError("Number of embeddings must match number of labels.")
    classes = np.unique(labels_np)
    names = list(class_names) if class_names is not None else [str(c) for c in classes]
    if len(names) != len(classes):
        raise ValueError("Length of class_names must match number of classes in labels.")

    cmap = plt.cm.get_cmap(cmap_name, len(classes))
    scatter_opts = {"s": 12, "alpha": 0.7}
    if scatter_kwargs:
        scatter_opts.update(scatter_kwargs)

    for idx, cls in enumerate(classes):
        mask = labels_np == cls
        ax.scatter(emb_np[mask, 0],
                   emb_np[mask, 1],
                   color=cmap(idx),
                   label=names[idx],
                   **scatter_opts)

    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)
    if title is not None:
        ax.set_title(title, pad=12, weight="bold")
    if limit is not None:
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(frameon=False, loc="best", ncol=2)
    return ax


def _sample_points_in_box(embeddings: np.ndarray,
                          labels: np.ndarray,
                          region_box: tuple[float, float, float, float],
                          samples_per_class: int,
                          rng: np.random.Generator) -> dict[int, np.ndarray]:
    """
    Select up to `samples_per_class` points per class within a rectangular region.
    """
    x_min, x_max, y_min, y_max = region_box
    in_box = (
        (embeddings[:, 0] >= x_min) & (embeddings[:, 0] <= x_max) &
        (embeddings[:, 1] >= y_min) & (embeddings[:, 1] <= y_max)
    )
    sampled: dict[int, np.ndarray] = {}
    for cls in np.unique(labels):
        cls_mask = (labels == cls) & in_box
        cls_indices = np.where(cls_mask)[0]
        if len(cls_indices) == 0:
            continue
        take = min(samples_per_class, len(cls_indices))
        chosen = rng.choice(cls_indices, size=take, replace=False)
        sampled[int(cls)] = chosen
    return sampled


def plot_latent_space_2d(ax: Axes,
                         model: torch.nn.Module,
                         data_loader: Any,
                         device: str = "cpu",
                         class_names: Sequence[str] | None = None,
                         title: str | None = None,
                         limit: float | None = 10.0,
                         region_box: tuple[float, float, float, float] | None = None,
                         samples_per_class_in_region: int | None = None,
                         box_kwargs: dict[str, Any] | None = None,
                         highlight_kwargs: dict[str, Any] | None = None,
                         plot_region_samples: bool = True,
                         return_samples: bool = False,
                         rng: np.random.Generator | None = None):
    """
    Scatter plot of 2D embeddings produced by `model` on `data_loader`, coloured by class.

    Args:
        ax (Axes): Matplotlib axis to draw on.
        model (torch.nn.Module): Model that returns a 2D embedding for a batch.
        data_loader (DataLoader): Yields (images, labels).
        device (str): Device for model/data.
        class_names (Sequence[str] | None): Optional class labels; defaults to 0..N-1.
        title (str | None): Title override.
        limit (float | None): If set, axis limits are [-limit, limit] to reflect bounded latent space.
        region_box (tuple | None): (x_min, x_max, y_min, y_max) to highlight a rectangle and sample points.
        samples_per_class_in_region (int | None): If set, randomly sample up to this many points per class inside `region_box`.
        box_kwargs (dict | None): Styling for the region rectangle.
        highlight_kwargs (dict | None): Styling for sampled points overlay.
        plot_region_samples (bool): If True, scatter the sampled points inside the region.
        return_samples (bool): If True, return (ax, sampled_indices_by_class); otherwise return ax.
        rng (np.random.Generator | None): Optional random generator for reproducible sampling.

    Returns:
        Axes: The axis drawn on.
    """
    model.eval()
    model.to(device)
    all_embeds = []
    all_labels = []

    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.to(device)
            emb = model(batch_x)
            if isinstance(emb, (tuple, list)):
                emb = emb[0]
            all_embeds.append(emb.detach().cpu())
            all_labels.append(batch_y)

    embeds = torch.cat(all_embeds)
    labels = torch.cat(all_labels)

    print(f"Embedding extreme values: min={embeds.min().item():.4f}, max={embeds.max().item():.4f}")

    ax = plot_embedding_scatter(
        ax,
        embeddings=embeds,
        labels=labels,
        class_names=class_names,
        title=title if title is not None else "Latent space (2D)",
        limit=limit,
        x_label="z₁",
        y_label="z₂",
        cmap_name="tab10",
        scatter_kwargs={"s": 12, "alpha": 0.7},
    )
    sampled_indices: dict[int, np.ndarray] = {}
    if region_box is not None:
        rect_kwargs = {"fill": False, "edgecolor": "#444", "linewidth": 1.2, "linestyle": "--"}
        if box_kwargs:
            rect_kwargs.update(box_kwargs)
        x0, x1, y0, y1 = region_box
        x_min, x_max = sorted((x0, x1))
        y_min, y_max = sorted((y0, y1))
        ax.add_patch(plt.Rectangle((x_min, y_min),
                                   x_max - x_min,
                                   y_max - y_min,
                                   **rect_kwargs))

        if samples_per_class_in_region is not None and samples_per_class_in_region > 0:
            emb_np = _to_numpy(embeds)
            lbl_np = _to_numpy(labels)
            generator = rng if rng is not None else np.random.default_rng()
            sampled_indices = _sample_points_in_box(emb_np,
                                                    lbl_np,
                                                    (x_min, x_max, y_min, y_max),
                                                    samples_per_class_in_region,
                                                    generator)
            if plot_region_samples and sampled_indices:
                all_idx = np.concatenate(list(sampled_indices.values()))
                highlight_opts = {
                    "facecolors": "none",
                    "edgecolors": "#222222",
                    "s": 80,
                    "linewidths": 1.4,
                    "label": "Region samples",
                }
                if highlight_kwargs:
                    highlight_opts.update(highlight_kwargs)
                ax.scatter(emb_np[all_idx, 0], emb_np[all_idx, 1], **highlight_opts)

    return (ax, sampled_indices) if return_samples else ax


def plot_triplet_training_curves(ax_loss: Axes,
                                 ax_dist: Axes,
                                 checkpoint_path: str | Path,
                                 title_loss: str | None = None,
                                 title_dist: str | None = None,
                                 show_best_epoch: bool = True) -> tuple[Axes, Axes]:
    """
    Plot training/validation loss and mean positive/negative distances from a triplet run.

    Args:
        ax_loss (Axes): Axis for loss curves.
        ax_dist (Axes): Axis for distance curves.
        checkpoint_path (str | Path): Path to the saved model checkpoint containing histories in `extra`.
        title_loss (str | None): Optional loss plot title.
        title_dist (str | None): Optional distance plot title.

    Returns:
        (Axes, Axes): The two axes populated.
    """
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    extra = checkpoint.get("extra", {}) or {}

    train_losses = extra.get("train_loss_history")
    val_losses = extra.get("val_loss_history")
    train_pos = extra.get("train_pos_dists")
    train_neg = extra.get("train_neg_dists")
    val_pos = extra.get("val_pos_dists")
    val_neg = extra.get("val_neg_dists")
    best_epoch = None
    if show_best_epoch:
        if "epoch" in checkpoint:
            best_epoch = checkpoint.get("epoch", None)
            if best_epoch is not None:
                best_epoch += 1  # stored as zero-based
        elif "best_epoch" in extra:
            best_epoch = extra.get("best_epoch")

    if any(x is None for x in (train_losses, val_losses, train_pos, train_neg, val_pos, val_neg)):
        raise ValueError("Checkpoint extra must contain loss and distance histories for plotting.")

    # Loss curves
    epochs_loss = np.arange(1, len(train_losses) + 1)
    ax_loss.plot(epochs_loss, train_losses, label="Train loss", color="#4878d0", linewidth=2)
    ax_loss.plot(epochs_loss, val_losses, label="Val loss", color="#d65f5f", linewidth=2)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title(title_loss if title_loss is not None else "Triplet loss", pad=10, weight="bold")
    ax_loss.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    if show_best_epoch and best_epoch is not None:
        ax_loss.axvline(best_epoch, color="#6acc64", linestyle="--", linewidth=1.5, label=f"Best epoch ({best_epoch})")
    ax_loss.legend(frameon=False)
    ax_loss.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Distance curves
    epochs_dist = np.arange(1, len(train_pos) + 1)
    ax_dist.plot(epochs_dist, train_pos, label="Train d_pos", color="#6acc64", linewidth=2)
    ax_dist.plot(epochs_dist, train_neg, label="Train d_neg", color="#ee854a", linewidth=2)
    ax_dist.plot(epochs_dist, val_pos, label="Val d_pos", color="#1f9e89", linewidth=2, linestyle="-.")
    ax_dist.plot(epochs_dist, val_neg, label="Val d_neg", color="#8c2d04", linewidth=2, linestyle="-.")
    ax_dist.set_xlabel("Epoch")
    ax_dist.set_ylabel("Distance")
    ax_dist.set_title(title_dist if title_dist is not None else "Mean pairwise distances", pad=10, weight="bold")
    ax_dist.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    if show_best_epoch and best_epoch is not None:
        ax_dist.axvline(best_epoch, color="#6acc64", linestyle="--", linewidth=1.5, label=f"Best epoch ({best_epoch})")
    ax_dist.legend(frameon=False)
    ax_dist.xaxis.set_major_locator(MaxNLocator(integer=True))

    return ax_loss, ax_dist


def _prepare_image_for_display(image: np.ndarray) -> tuple[np.ndarray, str | None]:
    """
    Shape images to HxW or HxWx3 for imshow; return cmap when single-channel.
    """
    if image.ndim == 3:
        # Either HWC or CHW
        if image.shape[-1] == 1:
            img = np.squeeze(image, axis=-1)
            return img, "gray"
        if image.shape[0] == 1 and image.shape[0] < image.shape[-1]:
            img = np.squeeze(image, axis=0)
            return img, "gray"
        if image.shape[0] in (1, 3):
            img = np.transpose(image, (1, 2, 0))
            return img, None
    if image.ndim == 2:
        return image, "gray"
    if image.ndim == 4:
        # Unexpected extra batch dim; flatten it if possible
        return _prepare_image_for_display(image[0])
    return image, None


def plot_misclassified_examples(model_checkpoint: str | Path,
                                model_class: type,
                                data_loader: torch.utils.data.DataLoader,
                                device: str = "cpu",
                                class_names: Sequence[str] | None = None,
                                max_examples_per_class: int = 10,
                                figsize: tuple[float, float] | None = None,
                                title: str | None = None) -> plt.Figure:
    """
    Plot up to `max_examples_per_class` misclassified examples per true label.

    Args:
        model_checkpoint (str | Path): Path to the saved model checkpoint.
        model_class (type): Model class to reconstruct the model (supports FCModel).
        data_loader (torch.utils.data.DataLoader): Loader providing (images, labels).
        device (str): Device to run inference on.
        class_names (Sequence[str] | None): Optional class labels; defaults to 0..N-1.
        max_examples_per_class (int): Number of misclassified samples to show per true label.
        figsize (tuple[float, float] | None): Optional figure size override.

    Returns:
        matplotlib.figure.Figure: The created figure.
    """
    if model_class == FCModel:
        model = FCModel.load_from_checkpoint(model_checkpoint, device=device)
    else:
        raise NotImplementedError("Only FCModel is supported for checkpoint loading.")
    num_classes = next(iter(data_loader))[1].max().item() + 1  # rough estimate
    labels = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]
    if len(labels) < num_classes:
        labels.extend(str(i) for i in range(len(labels), num_classes))

    misclassified: list[list[tuple[np.ndarray, int, int]]] = [[] for _ in range(num_classes)]

    for batch_x, batch_y in data_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        with torch.no_grad():
            logits = model(batch_x)
            preds = torch.argmax(logits, dim=1)
        batch_np = batch_x.cpu().numpy()
        for img, true_label, pred_label in zip(batch_np, batch_y.cpu().tolist(), preds.cpu().tolist()):
            if true_label == pred_label:
                continue
            if len(misclassified[true_label]) >= max_examples_per_class:
                continue
            misclassified[true_label].append((img, true_label, pred_label))
        if all(len(lst) >= max_examples_per_class for lst in misclassified):
            break

    n_rows = num_classes
    n_cols = max_examples_per_class
    fig_width = 1.6 * n_cols
    fig_height = 1.6 * n_rows
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize or (fig_width, fig_height))
    if n_rows == 1:
        axes = np.array([axes])
    if n_cols == 1:
        axes = axes.reshape(n_rows, 1)

    for row_idx in range(n_rows):
        row_axes = axes[row_idx]
        samples = misclassified[row_idx]
        for col_idx in range(n_cols):
            ax = row_axes[col_idx]
            if col_idx < len(samples):
                img, true_label, pred_label = samples[col_idx]
                disp_img, cmap = _prepare_image_for_display(img)
                ax.imshow(disp_img, cmap=cmap, interpolation="nearest")
                ax.set_title(f"T:{labels[true_label]} | P:{labels[pred_label]}", fontsize=8)
            else:
                ax.axis("off")
            ax.set_xticks([])
            ax.set_yticks([])
        row_axes[0].set_ylabel(f"True {labels[row_idx]}", fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.suptitle(title if title is not None else "Misclassified examples (per true label)", y=0.88, weight="bold")
    return fig


def plot_mean_attributions_per_class(mean_attributions: dict[int, np.ndarray],
                                     class_names: Sequence[str] | None = None,
                                     cmap: str = "magma",
                                     ncols: int = 5,
                                     figsize: tuple[float, float] | None = None,
                                     title: str | None = None,
                                     abs_values: bool = True,
                                     ax: plt.Axes | np.ndarray | None = None,
                                     show_class_labels: bool = True) -> plt.Figure:
    """
    Visualize mean attribution maps per class on a grid.

    Args:
        mean_attributions (dict[int, np.ndarray]): Mapping from class index to mean attribution array.
        class_names (Sequence[str] | None): Optional class labels; defaults to indices.
        cmap (str): Colormap to use.
        ncols (int): Number of columns in the grid.
        figsize (tuple[float, float] | None): Optional figure size override.
        title (str | None): Optional figure title.
        abs_values (bool): If True, display absolute attributions.
        ax (plt.Axes | np.ndarray | None): If provided, render into this axis. If an array of axes
            matching the grid shape is provided, each class is drawn on its own axis with titles.
            If a single axis is provided, a montage is drawn inside it.
        show_class_labels (bool): If True, overlay class labels on tiles (montage mode) or titles (grid mode).
        ax (plt.Axes | None): Optional axis to plot on; if provided, a montage is drawn on this axis.

    Returns:
        matplotlib.figure.Figure: The created figure.
    """
    if not mean_attributions:
        raise ValueError("mean_attributions cannot be empty.")

    class_ids = sorted(mean_attributions.keys())
    label_map = {cls: (class_names[cls] if class_names is not None and cls < len(class_names) else str(cls))
                 for cls in class_ids}

    n_items = len(class_ids)
    nrows = math.ceil(n_items / ncols)
    if isinstance(ax, np.ndarray):
        axes = np.atleast_2d(ax)
        if axes.shape != (nrows, ncols):
            raise ValueError("Provided axes array must match the grid shape implied by ncols and number of classes.")
        fig = axes.ravel()[0].figure
        external_grid = True
        montage_axis: plt.Axes | None = None
    elif ax is not None:
        fig = ax.figure
        axes = None
        external_grid = False
        montage_axis = ax
    else:
        fig_w = 2.5 * ncols
        fig_h = 2.5 * nrows
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (fig_w, fig_h))
        axes = np.atleast_2d(axes).reshape(nrows, ncols)
        external_grid = False
        montage_axis = None

    # Compute global scale for consistent coloring.
    processed = {}
    for cls in class_ids:
        arr = np.asarray(mean_attributions[cls])
        processed[cls] = np.abs(arr) if abs_values else arr
    vmax = max(np.max(v) for v in processed.values())
    vmin = 0.0 if abs_values else min(np.min(v) for v in processed.values())

    if montage_axis is not None:
        # Build a montage and plot on the single provided axis.
        # Assume all attribution maps have the same spatial shape.
        sample_map = next(iter(processed.values()))
        h, w = sample_map.shape
        grid = np.full((nrows * h, ncols * w), vmin if not abs_values else 0.0)
        for idx, cls in enumerate(class_ids):
            r = idx // ncols
            c = idx % ncols
            grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = processed[cls]
        img = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        if title is not None:
            ax.set_title(title, fontsize=11, weight="bold")
        if show_class_labels:
            for idx, cls in enumerate(class_ids):
                r = idx // ncols
                c = idx % ncols
                ax.text(
                    (c + 0.5) * w,
                    (r + 0.1) * h,
                    f"Class {label_map[cls]}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                    bbox=dict(facecolor="white", alpha=0.7, edgecolor="none")
                )
        fig.colorbar(img, ax=montage_axis, fraction=0.046, pad=0.04, label="Attribution" + (" (abs)" if abs_values else ""))
    else:
        mappable = None
        for idx, cls in enumerate(class_ids):
            r = idx // ncols
            c = idx % ncols
            ax_cell = axes[r, c]
            img = ax_cell.imshow(processed[cls], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            mappable = img
            if show_class_labels:
                ax_cell.set_title(f"Class {label_map[cls]}", fontsize=10)
            ax_cell.set_xticks([])
            ax_cell.set_yticks([])

        # Hide unused axes.
        for idx in range(n_items, nrows * ncols):
            r = idx // ncols
            c = idx % ncols
            axes[r, c].axis("off")

        fig.tight_layout(rect=[0, 0, 0.9, 0.9])
        if title is not None and not external_grid:
            fig.suptitle(title, y=0.98, weight="bold")

        if mappable is not None:
            cbar = fig.colorbar(mappable, ax=axes, fraction=0.02, pad=0.01)
            cbar.set_label("Attribution" + (" (abs)" if abs_values else ""))

    return fig
