import torch
def build_optimiser(model: torch.nn.Module, h: dict):
    """
    Build an optimiser for the given model based on the hyperparameters in h.

    Args:
    -----
        model (torch.nn.Module): The neural network model.
        h (dict): Hyperparameter dictionary containing 'optimiser', 'lr', \
            and 'weight_decay'.

    Returns:
    --------
        optimiser (torch.optim.Optimizer): Configured optimiser.
    """
    optim_name = h.get('optimiser', 'adamw')
    lr = h.get('lr', 0.01)
    weight_decay = h.get('weight_decay', 0.0)

    if optim_name == 'adamw':
        optimiser = torch.optim.AdamW(model.parameters(),
                                      lr=lr,
                                      weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimiser name: {optim_name}")

    return optimiser

def build_scheduler(optimiser: torch.optim.Optimizer, h: dict):
    """
    Build a learning rate scheduler for the given optimiser based on the \
        hyperparameters in h.

    Args:
    -----
        optimiser (torch.optim.Optimizer): The optimiser for which to build the \
            scheduler.
        h (dict): Hyperparameter dictionary containing 'lr_scheduler' and 'step_size',\
            'gamma'.

    Returns:
    --------
        scheduler: Configured learning rate scheduler.
    """
    sched_name = h.get('lr_scheduler', 'step_lr')

    if sched_name == 'step_lr':
        step_size = h.get('step_size', 10)
        gamma = h.get('gamma', 0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimiser,
                                                    step_size=step_size,
                                                    gamma=gamma)
    elif sched_name == 'cosine':
        max_epochs = h.get('max_epochs', 50)
        eta_min = h.get('eta_min', 0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser,
                                                               T_max=max_epochs,
                                                               eta_min=eta_min)
    else:
        raise ValueError(f"Unknown scheduler name: {sched_name}")

    return scheduler
