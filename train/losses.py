import torch
from torch import Tensor
from torch.nn.functional import pairwise_distance

class TripletLoss(torch.nn.Module):
    """
    Triplet loss function

    """
    def __init__(self, alpha: float = 1.0):
        """
        Initialise the TripletLoss module.

        Args:
        -----
            alpha (float): Margin parameter for the triplet loss.
        """
        super(TripletLoss, self).__init__()
        self.alpha = alpha

    def forward(self, input: Tensor, target_p: Tensor, target_n: Tensor) -> Tensor:
        """Runs the forward pass."""
        distance_positive = pairwise_distance(input, target_p, p=1, eps=0.0)
        distance_negative = pairwise_distance(input, target_n, p=1, eps=0.0)
        losses = torch.relu(distance_positive - distance_negative + self.alpha)
        return losses.mean()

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
    elif loss_name == 'triplet':
        alpha = h.get('triplet_alpha', 1.0)
        loss_fn = TripletLoss(alpha=alpha)
    else:
        raise ValueError(f"Unknown loss function name: {loss_name}")

    return loss_fn
