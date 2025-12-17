from __future__ import annotations

from pathlib import Path
from typing import Dict
import numpy as np

import torch
from captum.attr import IntegratedGradients

from model.models import FCModel

def compute_integrated_gradients(model: torch.nn.Module,
                                 input_tensor: torch.Tensor,
                                 target_class: int,
                                 baseline: torch.Tensor | None = None,
                                 steps: int = 50,
                                 method: str = "riemann_trapezoid") -> torch.Tensor:
    """
    Compute Integrated Gradients for the given input tensor and target class.

    Args:
    -----
        model (torch.nn.Module): The neural network model.
        input_tensor (torch.Tensor): The input tensor for which to compute attributions.
        target_class (int): The target class index for which to compute attributions.
        baseline (torch.Tensor): The baseline tensor. If None, a zero tensor is used.
        steps (int): Number of steps for the integrated gradients computation.
        method (str): Approximation method; use "riemann_trapezoid" to avoid numpy.legendre dependency.

    Returns:
    --------
        attributions (torch.Tensor): The computed attributions for the input tensor.
    """
    if baseline is None:
        baseline = torch.zeros_like(input_tensor)
    baseline = baseline.to(input_tensor.device)

    ig = IntegratedGradients(model)
    attributions = ig.attribute(input_tensor,
                                baselines=baseline,
                                target=target_class,
                                n_steps=steps,
                                method=method)
    return attributions

def deduce_correct_classifications(model: torch.nn.Module,
                                   data_loader: torch.utils.data.DataLoader,
                                   device: str) -> list[bool]:
    """
    Deduce which samples in the data loader are correctly classified by the model.

    Args:
    -----
        model (torch.nn.Module): The neural network model.
        data_loader (torch.utils.data.DataLoader): DataLoader containing the dataset.
        device (str): Device to run the computations on.

    Returns:
    --------
        correct_classifications (list[bool]): List indicating whether each sample is correctly classified.
    """
    model.eval()
    correct_classifications = []

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            corrects = preds.eq(labels).cpu().numpy().tolist()
            correct_classifications.extend(corrects)

    return correct_classifications

def calc_mean_ig_accross_dataset(model_path: Path, 
                                 model_class: type,
                                 data_loader: torch.utils.data.DataLoader,
                                 device: str,
                                 steps: int = 50,
                                 method: str = "riemann_trapezoid") -> Dict[int, np.ndarray]:
    """
    Calculate the mean Integrated Gradients attribution across the entire dataset.

    Args:
    -----
        model_path (Path): Path to the saved model.
        model_class (torch.nn.Module): The class of the model to instantiate.
        data_loader (torch.utils.data.DataLoader): DataLoader containing the dataset.
        device (torch.device): Device to run the computations on.
        steps (int): Number of steps for the integrated gradients computation.
        method (str): Approximation method; default avoids numpy.legendre dependency.

    Returns:
    --------
        dict[int, np.ndarray]: Mean Integrated Gradients heatmap per class (correctly classified samples only).
    """
    if model_class == FCModel:
        model = FCModel.load_from_checkpoint(model_path, device=device)
    else:
        raise NotImplementedError("Only FCModel is supported for checkpoint loading here.")

    correct_classifications = deduce_correct_classifications(model, data_loader, device)

    ig = IntegratedGradients(model)

    sum_attr: Dict[int, torch.Tensor] = {}
    count_attr: Dict[int, int] = {}

    sample_idx = 0
    for inputs, labels in data_loader:
        # print("Processing batch starting at sample index:", sample_idx)
        inputs, labels = inputs.to(device), labels.to(device)
        batch_size = labels.size(0)

        # Filter to correctly classified samples if requested.
        mask = torch.tensor(
            correct_classifications[sample_idx: sample_idx + batch_size],
            device=device,
            dtype=torch.bool)
        sample_idx += batch_size
        if mask.sum() == 0:
            continue

        inputs_sel = inputs[mask]
        labels_sel = labels[mask]

        baselines = torch.zeros_like(inputs_sel)
        attributions = ig.attribute(inputs_sel,
                                    baselines=baselines,
                                    target=labels_sel,
                                    n_steps=steps,
                                    method=method)

        # Collapse channel dimension to a single heatmap and accumulate.
        if attributions.dim() == 4:  # (B, H, W, C) or (B, C, H, W)
            # Try to guess channel last vs first.
            if attributions.shape[1] in (1, 3) and attributions.shape[-1] not in (1, 3):
                heatmaps = attributions.abs().sum(dim=1)
            else:
                heatmaps = attributions.abs().sum(dim=-1)
        elif attributions.dim() == 3:
            heatmaps = attributions.abs()
        else:
            heatmaps = attributions.abs()

        for cls in labels_sel.unique().tolist():
            cls_mask = labels_sel == cls
            if cls_mask.sum() == 0:
                continue
            cls_attr = heatmaps[cls_mask].sum(dim=0)
            if cls not in sum_attr:
                sum_attr[cls] = cls_attr.detach().cpu()
                count_attr[cls] = cls_mask.sum().item()
            else:
                sum_attr[cls] += cls_attr.detach().cpu()
                count_attr[cls] += cls_mask.sum().item()

    mean_attr = {cls: (sum_attr[cls] / max(count_attr[cls], 1)).numpy()
                 for cls in sum_attr}

    return mean_attr
