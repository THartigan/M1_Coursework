import torch
from torch import Tensor
from torch.nn.functional import pairwise_distance, softplus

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
        distance_positive = pairwise_distance(input, target_p, p=2, eps=1e-6)
        distance_negative = pairwise_distance(input, target_n, p=2, eps=1e-6)
        losses = torch.relu(distance_positive - distance_negative + self.alpha)
        return losses.mean()


class BoundedTripletLoss(torch.nn.Module):
    """
    Triplet loss with a soft margin penalty to keep embeddings within a radius.
    Penalises norms exceeding `radius` with a softplus to avoid hard clipping.
    """
    def __init__(self, alpha: float = 1.0, radius: float = 10.0, penalty_weight: float = 1.0,
                 l2_normalize: bool = False):
        super().__init__()
        self.alpha = alpha
        self.radius = radius
        self.penalty_weight = penalty_weight
        self.l2_normalize = l2_normalize

    def forward(self, anchor: Tensor, positive: Tensor, negative: Tensor) -> Tensor:
        """
        Runs the forward pass.
        Args:
        -----
            anchor (Tensor): Anchor embeddings.
            positive (Tensor): Positive embeddings.
            negative (Tensor): Negative embeddings.
        Returns:
        --------
            loss (Tensor): Computed bounded triplet loss.
        """
        if self.l2_normalize:
            anchor = torch.nn.functional.normalize(anchor, p=2, dim=1)
            positive = torch.nn.functional.normalize(positive, p=2, dim=1)
            negative = torch.nn.functional.normalize(negative, p=2, dim=1)

        d_pos = pairwise_distance(anchor, positive, p=2, eps=1e-6)
        d_neg = pairwise_distance(anchor, negative, p=2, eps=1e-6)
        triplet_term = torch.relu(d_pos - d_neg + self.alpha).mean()

        if self.penalty_weight == 0.0:
            return triplet_term

        # soft margin penalty when norm exceeds radius
        norms = torch.linalg.norm(torch.stack([anchor, positive, negative], dim=0), dim=2)
        penalty = softplus(norms - self.radius).mean()

        return triplet_term + self.penalty_weight * penalty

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
    elif loss_name == 'bounded_triplet':
        alpha = h.get('triplet_alpha', 1.0)
        radius = h.get('latent_radius', 10.0)
        penalty_weight = h.get('latent_penalty_weight', 1.0)
        l2_normalize = h.get('latent_l2_normalize', False)
        loss_fn = BoundedTripletLoss(alpha=alpha,
                                     radius=radius,
                                     penalty_weight=penalty_weight,
                                     l2_normalize=l2_normalize)
    else:
        raise ValueError(f"Unknown loss function name: {loss_name}")

    return loss_fn
