import torch

def build_loss(h: dict):
    """
    Build a loss function based on the hyperparameters in h.

    Args:
    -----
        h (dict): Hyperparameter dictionary containing 'loss'.

    Returns:
    --------
        loss_fn (callable): Configured loss function.
    """
    loss_name = h.get('loss', 'cross_entropy')

    if loss_name == 'weighted_cross_entropy':
        class_weights = h.get('class_weights', None)
        label_smoothing = h.get('label_smoothing', 0.0)
        if class_weights is not None:
            class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
            loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights_tensor,
                                                label_smoothing=label_smoothing)
        else:
            loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    elif loss_name == 'cross_entropy':
        label_smoothing = h.get('label_smoothing', 0.0)
        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    else:
        raise ValueError(f"Unknown loss function name: {loss_name}")

    return loss_fn
