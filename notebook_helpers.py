import numpy as np
import matplotlib.pyplot as plt
from train.training import EvalImbalanced
from IPython.display import Markdown, display
import pandas as pd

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
    ax.set_title(title)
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