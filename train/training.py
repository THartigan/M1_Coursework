from typing import Callable
from train.callbacks import EarlyStopper, ModelCheckpointer
import torch
import optuna
from dataclasses import dataclass
from typing import Optional, Any
from model.models import FCModel
from pathlib import Path
from train.losses import build_loss
from torch.nn.functional import pairwise_distance

def train_one_run(model: torch.nn.Module,
                  train_loader: torch.utils.data.DataLoader,
                  val_loader: torch.utils.data.DataLoader,
                  optimiser: torch.optim.Optimizer,
                  scheduler: Optional[Any],
                  criterion: torch.nn.Module,
                  device: str,
                  run_config: dict,
                  evaluator: Callable,
                  early_stopper: EarlyStopper | None = None,
                  checkpointer: ModelCheckpointer | None = None,
                  val_target: str = "f1_macro",
                  trial: optuna.Trial | None = None):
    """
    Train the model for one run.
    Args:
    -----
        model (torch.nn.Module): The neural network model to train.
        train_loader (torch.utils.data.DataLoader): DataLoader for training data.
        val_loader (torch.utils.data.DataLoader): DataLoader for validation data.
        optimiser (torch.optim.Optimizer): Optimiser for training.
        scheduler (torch.optim.lr_scheduler): Learning rate scheduler.
        criterion (torch.nn.Module): Loss function.
        device (str): Device to run the training on ('cpu', 'mps' or 'cuda').
        num_epochs (int): Number of epochs to train.
        early_stopper (EarlyStopper | None): Early stopping utility.
        model_checkpointer (ModelCheckpointer | None): Model checkpointing utility.
        trial (optuna.Trial | None): Optuna trial for hyperparameter optimization.

    Returns:
    --------
        dict: Dictionary containing best validation metric and checkpoint path.
    """

    num_epochs = run_config.get('max_epochs', 50)
    model.to(device)
    if hasattr(criterion, 'to'):
        criterion.to(device)

    best_val = None
    train_losses: list[float] = []
    val_losses: list[float] = []
    train_macro_f1_history: list[float] = []
    val_macro_f1_history: list[float] = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        running_samples = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimiser.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimiser.step()
            running_loss += loss.item() * batch_X.size(0)
            running_samples += batch_X.size(0)

        epoch_train_loss = running_loss / running_samples if running_samples > 0 else 0.0
        train_losses.append(epoch_train_loss)

        val_metric = evaluator(model,
                               val_loader,
                               device,
                               num_classes=run_config.get('num_classes', 10),
                               criterion=criterion)
        val_losses.append(val_metric.loss)
        val_macro_f1_history.append(val_metric.macro_f1)

        # Track training macro F1 each epoch for plotting (no loss to save time).
        train_metric = evaluator(model,
                                 train_loader,
                                 device,
                                 num_classes=run_config.get('num_classes', 10),
                                 criterion=None)
        train_macro_f1_history.append(train_metric.macro_f1)

        if val_target == "f1_macro":
            val_target_value = val_metric.macro_f1
        elif val_target == "accuracy":
            val_target_value = val_metric.accuracy
        elif val_target == "loss":
            val_target_value = val_metric.loss
        elif val_target == "balanced_accuracy":
            val_target_value = val_metric.balanced_accuracy
        else:
            raise ValueError(f"Unknown val_target: {val_target}")

        if checkpointer is not None:
            checkpointer.step(val_target_value,
                              model,
                              optimiser,
                              scheduler,
                              epoch,
                              extra={
                                  'best_full_metrics': val_metric,
                                  'train_loss_history': train_losses.copy(),
                                  'val_loss_history': val_losses.copy(),
                                  'train_macro_f1_history': train_macro_f1_history.copy(),
                                  'val_macro_f1_history': val_macro_f1_history.copy()
                              })

        if scheduler is not None:
            scheduler.step()

        if trial is not None:
            trial.report(val_target_value, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if early_stopper is not None and early_stopper.step(val_target_value):
            # print(f"Early stopping at epoch {epoch+1}")
            break

        best_val = val_metric if (best_val is None) else best_val
        # print(f"Epoch {epoch+1}/{num_epochs}, Validation Macro F1: {\
        #     val_metric.macro_f1:.4f}")

    if checkpointer is not None and checkpointer.best_path is not None and checkpointer.best_path.exists():
        checkpoint = torch.load(checkpointer.best_path, weights_only=False)
        extra = checkpoint.get("extra", {}) or {}
        if checkpointer.best_extra is not None and "best_full_metrics" in checkpointer.best_extra:
            extra["best_full_metrics"] = checkpointer.best_extra["best_full_metrics"]
        extra["train_loss_history"] = train_losses
        extra["val_loss_history"] = val_losses
        extra["train_macro_f1_history"] = train_macro_f1_history
        extra["val_macro_f1_history"] = val_macro_f1_history
        checkpoint["extra"] = extra
        checkpointer.best_extra = extra
        torch.save(checkpoint, checkpointer.best_path)

    return {
        'best_val_metric': early_stopper.best if early_stopper is not None
            else best_val,
        'best_checkpoint_path': checkpointer.best_path if checkpointer is not None
            else None,
        'best_full_metrics': checkpointer.best_extra if checkpointer is not None
            else None,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_macro_f1_history': train_macro_f1_history,
        'val_macro_f1_history': val_macro_f1_history
    }

def latent_space_model_trainer(model: torch.nn.Module,
                               train_loader: torch.utils.data.DataLoader,
                               val_loader: torch.utils.data.DataLoader,
                               optimiser: torch.optim.Optimizer,
                               scheduler: Optional[Any],
                               criterion: torch.nn.Module,
                               device: str,
                               run_config: dict,
                               early_stopper: EarlyStopper | None = None,
                               checkpointer: ModelCheckpointer | None = None,
                               val_target: str = "loss",
                               trial: optuna.Trial | None = None):
    """
    Train a model to learn a latent space with triplet-style batches.

    Args:
    -----
        model (torch.nn.Module): Model producing embeddings.
        train_loader (torch.utils.data.DataLoader): Yields (anchor, positive, negative, label).
        val_loader (torch.utils.data.DataLoader): Same format as train_loader.
        optimiser (torch.optim.Optimizer): Optimiser for training.
        scheduler (torch.optim.lr_scheduler | None): Learning rate scheduler.
        criterion (torch.nn.Module): Triplet loss (or compatible) function.
        device (str): Device to run the training on ('cpu', 'mps' or 'cuda').
        run_config (dict): Contains 'max_epochs' and any metadata to persist.
        early_stopper (EarlyStopper | None): Early stopping utility.
        checkpointer (ModelCheckpointer | None): Checkpoint saver.
        val_target (str): Monitored metric, default "loss" (lower is better).
        trial (optuna.Trial | None): For hyperparameter optimisation.

    Returns:
    --------
        dict: Histories and best checkpoint info.
    """

    num_epochs = run_config.get('max_epochs', 50)
    model.to(device)
    if hasattr(criterion, 'to'):
        criterion.to(device)

    def _compute_triplet_step(anchor: torch.Tensor,
                              positive: torch.Tensor,
                              negative: torch.Tensor):
        """Run model forward on a triplet and return loss and mean distances."""
        a_emb = model(anchor)
        p_emb = model(positive)
        n_emb = model(negative)
        loss_val = criterion(a_emb, p_emb, n_emb)
        with torch.no_grad():
            d_pos = pairwise_distance(a_emb, p_emb, p=2).mean().item()
            d_neg = pairwise_distance(a_emb, n_emb, p=2).mean().item()
        return loss_val, d_pos, d_neg

    best_val_metric = None
    train_losses: list[float] = []
    val_losses: list[float] = []
    train_pos_dists: list[float] = []
    train_neg_dists: list[float] = []
    val_pos_dists: list[float] = []
    val_neg_dists: list[float] = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        running_pos = 0.0
        running_neg = 0.0
        train_batches = 0

        for anchor, positive, negative, _ in train_loader:
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            optimiser.zero_grad()
            loss, d_pos, d_neg = _compute_triplet_step(anchor, positive, negative)
            loss.backward()
            optimiser.step()
            running_loss += loss.item()
            running_pos += d_pos
            running_neg += d_neg
            train_batches += 1

        epoch_train_loss = running_loss / train_batches if train_batches > 0 else 0.0
        epoch_train_pos = running_pos / train_batches if train_batches > 0 else 0.0
        epoch_train_neg = running_neg / train_batches if train_batches > 0 else 0.0

        train_losses.append(epoch_train_loss)
        train_pos_dists.append(epoch_train_pos)
        train_neg_dists.append(epoch_train_neg)

        # Validation
        model.eval()
        val_running_loss = 0.0
        val_running_pos = 0.0
        val_running_neg = 0.0
        val_batches = 0
        with torch.no_grad():
            for anchor, positive, negative, _ in val_loader:
                anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
                loss, d_pos, d_neg = _compute_triplet_step(anchor, positive, negative)
                val_running_loss += loss.item()
                val_running_pos += d_pos
                val_running_neg += d_neg
                val_batches += 1

        epoch_val_loss = val_running_loss / val_batches if val_batches > 0 else 0.0
        epoch_val_pos = val_running_pos / val_batches if val_batches > 0 else 0.0
        epoch_val_neg = val_running_neg / val_batches if val_batches > 0 else 0.0

        val_losses.append(epoch_val_loss)
        val_pos_dists.append(epoch_val_pos)
        val_neg_dists.append(epoch_val_neg)

        if val_target == "loss":
            val_target_value = epoch_val_loss
        elif val_target == "pos_dist":
            val_target_value = epoch_val_pos
        elif val_target == "neg_dist":
            # Higher is better for negative distances
            val_target_value = epoch_val_neg
        else:
            raise ValueError(f"Unknown val_target: {val_target}")

        if checkpointer is not None:
            checkpointer.step(val_target_value,
                              model,
                              optimiser,
                              scheduler,
                              epoch,
                              extra={
                                  'train_loss_history': train_losses.copy(),
                                  'val_loss_history': val_losses.copy(),
                                  'train_pos_dists': train_pos_dists.copy(),
                                  'train_neg_dists': train_neg_dists.copy(),
                                  'val_pos_dists': val_pos_dists.copy(),
                                  'val_neg_dists': val_neg_dists.copy(),
                              })

        if scheduler is not None:
            scheduler.step()

        if trial is not None:
            trial.report(val_target_value, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if early_stopper is not None and early_stopper.step(val_target_value):
            break

        if best_val_metric is None:
            best_val_metric = val_target_value
        else:
            if val_target in ("loss", "pos_dist"):
                best_val_metric = min(best_val_metric, val_target_value)
            elif val_target == "neg_dist":
                best_val_metric = max(best_val_metric, val_target_value)

    # Update checkpoint extra with full histories (aligns with train_one_run behaviour)
    if checkpointer is not None and checkpointer.best_path is not None and checkpointer.best_path.exists():
        checkpoint = torch.load(checkpointer.best_path, weights_only=False)
        extra = checkpoint.get("extra", {}) or {}
        extra["train_loss_history"] = train_losses
        extra["val_loss_history"] = val_losses
        extra["train_pos_dists"] = train_pos_dists
        extra["train_neg_dists"] = train_neg_dists
        extra["val_pos_dists"] = val_pos_dists
        extra["val_neg_dists"] = val_neg_dists
        checkpoint["extra"] = extra
        checkpointer.best_extra = extra
        torch.save(checkpoint, checkpointer.best_path)

    return {
        'best_val_metric': early_stopper.best if early_stopper is not None else best_val_metric,
        'best_checkpoint_path': checkpointer.best_path if checkpointer is not None else None,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_pos_dists': train_pos_dists,
        'train_neg_dists': train_neg_dists,
        'val_pos_dists': val_pos_dists,
        'val_neg_dists': val_neg_dists
    }

@dataclass
class EvalImbalanced():
    """
    Results from evaluating a model on an imbalanced multiclass classification task.
    """
    loss: float
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    per_class_precision: torch.Tensor
    per_class_recall: torch.Tensor
    per_class_f1: torch.Tensor
    confusion_matrix: torch.Tensor
    all_probs: torch.Tensor | None = None
    all_labels: torch.Tensor | None = None


def evaluate_imbalanced_multiclass(model: torch.nn.Module,
                   data_loader: torch.utils.data.DataLoader,
                   device: str,
                   num_classes: int,
                   criterion: torch.nn.Module | None = None) -> EvalImbalanced:
    """
    Evaluate the model on the given data loader

    Args:
    -----
        model (torch.nn.Module): The neural network model to evaluate.
        data_loader (torch.utils.data.DataLoader): DataLoader for evaluation data.
        device (str): Device to run the evaluation on ('cpu', 'mps' or 'cuda').
        num_classes (int): Number of classes in the classification task.
        criterion (torch.nn.Module | None): Loss function to compute loss during\
              evaluation.

    Returns:
    --------
        EvalImbalanced: Evaluation metrics for imbalanced multiclass classification.
    """

    with torch.no_grad():
        model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        total_loss = 0.0
        total_samples = 0

        for batch_X, batch_y in data_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            logits = model(batch_X)
            probs = torch.softmax(logits, dim=1)
            if criterion is not None:
                loss = criterion(logits, batch_y)
                total_loss += loss.item() * batch_X.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(batch_y.cpu())
            all_probs.append(probs.cpu())
            total_samples += batch_X.size(0)

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        all_probs = torch.cat(all_probs)

        accuracy = (all_preds == all_labels).float().mean().item()

        per_class_tp = torch.zeros(num_classes)
        per_class_fp = torch.zeros(num_classes)
        per_class_fn = torch.zeros(num_classes)

        for cls in range(num_classes):
            per_class_tp[cls] = ((all_preds == cls) & (all_labels == cls)).sum().item()
            per_class_fp[cls] = ((all_preds == cls) & (all_labels != cls)).sum().item()
            per_class_fn[cls] = ((all_preds != cls) & (all_labels == cls)).sum().item()

        per_class_precision = per_class_tp / (per_class_tp + per_class_fp + 1e-8)
        per_class_recall = per_class_tp / (per_class_tp + per_class_fn + 1e-8)
        per_class_f1 = 2 * (per_class_precision * per_class_recall) / \
            (per_class_precision + per_class_recall + 1e-8)
        balanced_accuracy = per_class_recall.mean().item()
        macro_f1 = per_class_f1.mean().item()
        confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)
        for t, p in zip(all_labels, all_preds):
            confusion_matrix[t, p] += 1
        avg_loss = total_loss / total_samples if criterion is not None else 0.0

    return EvalImbalanced(
        loss=avg_loss,
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        macro_f1=macro_f1,
        per_class_precision=per_class_precision,
        per_class_recall=per_class_recall,
        per_class_f1=per_class_f1,
        confusion_matrix=confusion_matrix,
        all_probs=all_probs,
        all_labels=all_labels
    )

def eval_from_checkpoint(checkpoint_path: Path,
                         model_class: type,
                         data_loader: torch.utils.data.DataLoader,
                         device: str,
                         num_classes: int) -> EvalImbalanced:
    """
    Load a model from checkpoint and evaluate it.

    Args:
    -----
        checkpoint_path (str): Path to the model checkpoint.
        model (torch.nn.Module): The neural network model architecture.
        data_loader (torch.utils.data.DataLoader): DataLoader for evaluation data.
        device (str): Device to run the evaluation on ('cpu', 'mps' or 'cuda').
        num_classes (int): Number of classes in the classification task.
        criterion (torch.nn.Module | None): Loss function to compute loss during\
              evaluation.

    Returns:
    --------
        EvalImbalanced: Evaluation metrics for imbalanced multiclass classification.
    """

    checkpoint = torch.load(checkpoint_path, weights_only=False)
    hyperparams = checkpoint.get('hyperparameters', {})

    if model_class == FCModel:
        def construct_hidden_sizes(hyperparameters: dict) -> list[int]:
            hidden_sizes = []
            num_hidden_layers = hyperparameters.get('num_layers', 2)
            for i in range(num_hidden_layers):
                hidden_sizes.append(hyperparameters.get(f'layer_{i+1}_size', 128))
            return hidden_sizes

        hidden_sizes = construct_hidden_sizes(hyperparams)
        model = model_class(hidden_sizes=hidden_sizes,
                            input_size=checkpoint['run_config'].get('input_size', [28,28,1]),
                            output_size=checkpoint['run_config'].get('num_classes', 10),
                            dropout=hyperparams.get('dropout', 0.0))
        # warn if using defaults
        if 'input_size' not in checkpoint['run_config']:
            print("Warning: Using default input size for FCModel during evaluation.")
        if 'num_classes' not in checkpoint['run_config']:
            print("Warning: Using default num_classes for FCModel during evaluation.")
        if 'dropout' not in hyperparams:
            print("Warning: Using default dropout for FCModel during evaluation.")
    else:
        raise NotImplementedError("Model class not supported in eval_from_checkpoint.")

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    criterion = build_loss(hyperparams)

    return evaluate_imbalanced_multiclass(model,
                                         data_loader,
                                         device,
                                         num_classes,
                                         criterion)
