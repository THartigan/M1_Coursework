import math
from dataclasses import dataclass
from pathlib import Path
import torch

def is_better(current: float, best:float, mode: str, min_delta: float) -> bool:
    """
    Determine if the current metric is better than the best recorded metric.

    Args:
    -----
        current (float): Current value of the monitored metric.
        best (float): Best recorded value of the monitored metric.
        mode (str): "min" if lower is better, "max" if higher is better.
        min_delta (float): Minimum change to qualify as an improvement.

    Returns:
    --------
        bool: True if current is better than best, False otherwise.
    """

    if mode == "min":
        return current < best - min_delta
    elif mode == "max":
        return current > best + min_delta
    else:
        raise ValueError(f"Unknown mode: {mode}")

@dataclass
class EarlyStopper:
    """
    Early stopping utility to halt training when a monitored metric stops improving.

    Args:
    -----
         mode (str): "min" if lower is better, "max" if higher is better.
         patience (int): Number of epochs to wait for improvement before stopping.
         min_delta (float): Minimum change to qualify as an improvement.
    """
    mode: str = "max"
    patience: int = 10
    min_delta: float = 0.0
    best: float = -math.inf
    num_bad_epochs: int = 0
    stopped: bool = False

    def __post_init__(self):
        """
        Initisalise the best metric based on the mode.
        """

        if self.mode == "min":
            self.best = math.inf
        elif self.mode == "max":
            self.best = -math.inf
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def step(self, metric_value: float) -> bool:
        """
        Returns True if training should stop early.

        Args:
        -----
            metric_value (float): Current value of the monitored metric.

        Returns:
        --------
            bool: True if training should stop early, False otherwise.
        """

        if is_better(metric_value, self.best, self.mode, self.min_delta):
            self.best = metric_value
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        if self.num_bad_epochs >= self.patience:
            self.stopped = True

        return self.stopped

@dataclass
class ModelCheckpointer:
    dirpath: Path
    filename: str = "best_model.pt"
    mode: str = "max"
    best: float = -math.inf
    min_delta: float = 0.0
    best_path: Path | None = None
    best_extra: dict | None = None
    hyperparameters: dict | None = None
    run_config: dict | None = None

    def __post_init__(self):
        """
        Initialise the best metric based on the mode, and set the best_path, \
            creating the directory if it doesn't exist.
        """
        if self.mode == "min":
            self.best = math.inf
        elif self.mode == "max":
            self.best = -math.inf
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        self.dirpath.mkdir(parents=True, exist_ok=True)
        self.best_path = self.dirpath / self.filename

    def step(self,
             metric_value: float,
             model: torch.nn.Module,
             optimiser: torch.optim.Optimizer | None = None,
             scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
             epoch: int = 0,
             extra: dict | None = None) -> bool:
        """
        Save the model if the monitored metric has improved.

        Args:
        -----
            metric_value (float): Current value of the monitored metric.
            model (torch.nn.Module): The model to save.
            optimiser (torch.optim.Optimizer): The optimiser to save.
            scheduler (torch.optim.lr_scheduler.LRScheduler): The scheduler to save.
            epoch (int): Current epoch number.
            extra (dict): Any extra information to save.

        Returns:
        --------
            bool: True if the model was saved, False otherwise.
        """

        if not is_better(metric_value, self.best, self.mode, self.min_delta):
            return False

        self.best = metric_value

        state_dict = model.state_dict()

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': state_dict,
            'best_metric': self.best
        }

        if optimiser is not None:
            checkpoint['optimiser_state_dict'] = optimiser.state_dict()
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        if self.hyperparameters is not None:
            checkpoint['hyperparameters'] = self.hyperparameters
        if self.run_config is not None:
            checkpoint['run_config'] = self.run_config
        if extra is not None:
            checkpoint["extra"] = extra
            self.best_extra = extra

        if self.best_path is not None:
            torch.save(checkpoint, self.best_path)
        return True
