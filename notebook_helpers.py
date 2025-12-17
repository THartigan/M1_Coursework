import numpy as np
import matplotlib.pyplot as plt
from typing import Sequence
from matplotlib.axes import Axes
from train.training import EvalImbalanced
from IPython.display import Markdown, display
import pandas as pd
from optuna.trial import FrozenTrial
import seaborn as sns
import torch
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from plotting.plotting_functions import plot_embedding_scatter

def get_best_device() -> str:
    # NVIDIA GPUs
    if torch.cuda.is_available():
        return "cuda"

    # Apple Silicon (Metal)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    # Fallback
    return "cpu"

def display_sample_of_dset(Xtr: np.ndarray, ytr: np.ndarray):
    """
    Display a sample of the dataset images with their labels.
    Args:
    -----
        Xtr (np.ndarray): Array of training images.
        ytr (np.ndarray): Array of training labels.
    """
    # plot the first 320 images in the training set with their labels
    plt.figure(figsize=(15,16))
    for i in range(320):
        plt.subplot(25,40,i+1)
        plt.imshow(Xtr[i].reshape(28,28), cmap='gray')
        plt.title(str(ytr[i]))
        plt.axis('off')

    plt.savefig('train_images.pdf')

def plot_dataset_distribution(ytr: np.ndarray, title:str , ax=None):
    """
    Plot the distribution of classes in the dataset.
    Args:
    -----
        ytr (np.ndarray): Array of training labels.
        title (str): Title for the plot.
        ax (matplotlib.axes.Axes, optional): Axes to plot on. Defaults to None.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8,6))
    ax.hist(ytr, bins=np.arange(11)-0.5, edgecolor='black') # type: ignore
    ax.set_xticks(range(10))
    ax.set_xlabel('Digit')
    ax.set_ylabel('Count')
    ax.set_title(title, pad=12, weight="bold")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    return ax

def display_metrics(results: EvalImbalanced, prefix: str = "", class_names=None, normalise: bool = False):
    """Display evaluation metrics and the confusion matrix as a table.

    Args:
    -----
        results (EvalImbalanced): Evaluation results containing metrics.
        prefix (str): Optional prefix for headings.
        class_names: Optional iterable of class names (len = n_classes). Defaults to 0..n-1.
        normalise (bool): If True, normalise rows (each true class sums to 1).
    """
    display(
        Markdown(
            f"**{prefix}Evaluation Metrics:**  \n"
            f"- Accuracy: {results.accuracy:.4f}  \n"
            f"- Macro F1 Score: {results.macro_f1:.4f}  \n"
            f"- Balanced Accuracy: {results.balanced_accuracy:.4f}"
        )
    )

    cm = np.asarray(results.confusion_matrix)
    n = cm.shape[0]
    if class_names is None:
        class_names = list(range(n))

    cm_to_show = cm.astype(float)
    if normalise:
        eps = 1e-12
        cm_to_show = cm_to_show / (cm_to_show.sum(axis=1, keepdims=True) + eps)

    df = pd.DataFrame(cm_to_show, index=class_names, columns=class_names)
    df.index.name = "True"
    df.columns.name = "Pred"

    # Pretty display in notebooks
    try:
        styled = df.style.format("{:.2f}" if normalise else "{:.0f}")
        styled = styled.background_gradient(axis=None)
        display(styled)
    except Exception:
        display(df)

def display_training_comparison(initial_train_intermediates: dict[int, float],
                                retrained_trial: FrozenTrial) -> None:
    fig, ax = plt.subplots(figsize=(6.4,4.8))
    sns.lineplot(x=list(initial_train_intermediates.keys()), y=list(initial_train_intermediates.values()), label='Initial Training', ax=ax)
    sns.lineplot(x=list(retrained_trial.intermediate_values.keys()), y=list(retrained_trial.intermediate_values.values()), label='Retrained Model', ax=ax, linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation F1 Macro')
    ax.set_title('Training Progress Comparison', pad=12, weight="bold")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc='lower right', frameon=False)
    plt.show()

def compare_triplet_vs_analytic_loss(test_loss_fn: torch.nn.Module, one_dimensional_loss: callable):
    """
    Compare the bounded triplet loss function against an analytical loss function
    over a range of anchor values, keeping positive and negative fixed.
    Args:
        test_loss_fn (torch.nn.Module): The bounded triplet loss function to test.
        one_dimensional_loss (callable): The analytical loss function to compare against.
    """
    test_vals = np.linspace(1.0, 2.25, 300)
    loss_evals = []
    analytical_evals = []
    for val in test_vals:
        a = torch.tensor([val])
        p = torch.tensor([1])
        n = torch.tensor([2])
        loss = test_loss_fn.forward(a, p, n)
        loss_evals.append(loss.item())
        analytical_loss = one_dimensional_loss(val, 1.0, 2.0, 0.4)
        analytical_evals.append(analytical_loss)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(test_vals, loss_evals, label="BoundedTripletLoss")
    ax.plot(test_vals, analytical_evals, label="Analytical Loss", linestyle='dashed')
    ax.set_xlabel("Anchor Value")
    ax.set_ylabel("Loss")
    ax.set_title("Bounded Triplet Loss vs Anchor Value", pad=12, weight="bold")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(frameon=False)
    plt.show()

def plot_tsne_projection(X: np.ndarray,
                         y: np.ndarray,
                         title: str = "t-SNE Projection",
                         with_pca: bool = False,
                         ax: Axes | None = None,
                         class_names: Sequence[str] | None = None) -> Axes:
    """
    Plot a 2D t-SNE projection of the dataset.

    Args:
    -----
        X (np.ndarray): Input data of shape (num_samples, num_features).
        y (np.ndarray): Corresponding labels of shape (num_samples,).
        title (str): Title for the plot.
        with_pca (bool): Whether to apply PCA before t-SNE for dimensionality reduction.
        ax (Axes | None): Optional axis to draw on. If None, a new figure/axis is created.
        class_names (Sequence[str] | None): Optional class labels; defaults to 0..N-1.

    Returns:
    -------
        Axes: The axis that was drawn on.
    """
    features = X.reshape(X.shape[0], -1)
    if with_pca:
        pca = PCA(n_components=50)
        features = pca.fit_transform(features)

    tsne = TSNE(n_components=2, perplexity=5, random_state=1)
    X_embedded = tsne.fit_transform(features)

    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 4.8))

    plot_embedding_scatter(
        ax,
        embeddings=X_embedded,
        labels=y.astype(int),
        class_names=class_names,
        title=title,
        x_label="t-SNE 1",
        y_label="t-SNE 2",
        scatter_kwargs={"s": 8, "alpha": 0.6},
    )
    return ax


def display_samples_by_class(X: np.ndarray,
                             y: np.ndarray,
                             indices_by_class: dict[int, np.ndarray],
                             class_names: Sequence[str] | None = None,
                             max_per_class: int = 20,
                             ncols: int = 10,
                             figsize_per_cell: float = 1.4) -> None:
    """
    Display sampled images per class in a grid (one figure per class).

    Args:
        X (np.ndarray): Array of images (N, H, W[, C]).
        y (np.ndarray): Array of labels (N,).
        indices_by_class (dict[int, np.ndarray]): Mapping of class -> indices to show.
        class_names (Sequence[str] | None): Optional names for each class id.
        max_per_class (int): Maximum number of samples to display per class.
        ncols (int): Number of columns in each class grid.
        figsize_per_cell (float): Scaling factor for subplot cell size.
    """
    for cls, idxs in indices_by_class.items():
        cls_idxs = np.array(idxs, dtype=int)
        if cls_idxs.size == 0:
            continue
        cls_idxs = cls_idxs[:max_per_class]
        imgs = X[cls_idxs]
        labels = y[cls_idxs]

        n = len(cls_idxs)
        cols = max(1, ncols)
        rows = int(np.ceil(n / cols))

        fig, axes = plt.subplots(rows, cols, figsize=(cols * figsize_per_cell, rows * figsize_per_cell))
        axes_arr = np.atleast_1d(axes).ravel()

        for i, ax in enumerate(axes_arr):
            if i < n:
                img = imgs[i]
                if img.ndim == 2 or (img.ndim == 3 and img.shape[-1] == 1):
                    ax.imshow(img.squeeze(), cmap="gray")
                else:
                    ax.imshow(np.clip(img, 0, 1))
                ax.set_title(str(labels[i]), fontsize=8)
                ax.axis("off")
            else:
                ax.axis("off")

        cls_name = class_names[cls] if class_names is not None and cls < len(class_names) else str(cls)
        fig.suptitle(f"Class {cls} ({cls_name}) samples", fontsize=12, weight="bold")
        plt.tight_layout()
        plt.show()
