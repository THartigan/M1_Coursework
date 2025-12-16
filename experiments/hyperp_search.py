import optuna
import random
import numpy as np
import torch
import os
from typing import Optional

import data
from train.training import train_one_run, evaluate_imbalanced_multiclass
from model.models import FCModel
from train.optimisers import build_optimiser, build_scheduler
from train.losses import build_loss
from train.callbacks import EarlyStopper, ModelCheckpointer
from pathlib import Path


class OptunaExperiment():
    """
    Class to manage an Optuna hyperparameter optimization experiment.
    """

    def __init__(self, run_config: dict):
        """
        Initialize the OptunaExperiment with the given run configuration.

        Args:
        -----
            run_config (dict): Configuration dictionary containing experiment settings.
        """
        self.seed = run_config.get("seed", 42)
        self.set_seed()
        self.Xtr, self.ytr, self.Xval, self.yval = self.load_data(run_config)
        self.run_config = run_config

        self.ROOT_DIR = Path(__file__).parent.parent
        self.CHECKPOINT_DIR = self.ROOT_DIR / "checkpoints"
        self.CHECKPOINT_DIR.mkdir(exist_ok=True)

    def set_seed(self):
        """
        Set the random seed for reproducibility.

        Args:
        -----
            seed (int): The seed value to set.
        """

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)

    def load_data(self, run_config: dict):
        """
        Load datasets and build data loaders based on the run configuration.
        Args:
        -----
            run_config (dict): Configuration dictionary containing dataset settings.
        Returns:
        --------
            tuple: Loaded datasets (Xtr, ytr, Xval, yval).
        """
        # Load datasets and build data loaders
        return data.load_train_dataset(name=run_config["dataset_name"],
                                       val_size=run_config["val_size"])

    def sample_hidden_sizes(self, trial: optuna.Trial) -> list:
        """
        Sample a list of hidden layer sizes for a fully connected neural network.

        Args:
        -----
            trial (optuna.Trial): The Optuna trial object for hyperparameter optimization.

        Returns:
        --------
            list: A list of integers representing the sizes of hidden layers.
        """

        num_layers = trial.suggest_int("num_layers", 1, 6)
        hidden_sizes = []
        for i in range(num_layers):
            layer_size = trial.suggest_categorical(f"layer_{i+1}_size", [8, 16, 32, 64, 128, 256, 512])
            hidden_sizes.append(layer_size)
        return hidden_sizes

    def objective(self, trial: optuna.Trial):
        """
        Objective function for Optuna hyperparameter optimization.

        Args:
        -----
            trial (optuna.Trial): The Optuna trial object for hyperparameter optimization.

        Returns:
        --------
            float: The best validation metric achieved during training.
        """

        hyperparams = {
            "batch_size": trial.suggest_categorical("batch_size", [256]),
            "lr": trial.suggest_float("lr", 5e-6, 5e-3, log=True),
            "optimiser": trial.suggest_categorical("optimiser", ["adamw"]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True),
            "hidden_sizes": self.sample_hidden_sizes(trial), #
            "dropout": trial.suggest_float("dropout", 0.0, 0.2), #
            "scheduler": trial.suggest_categorical("scheduler", ["cosine", "none", "step_lr"]),
            "max_epochs": self.run_config["max_epochs"],
            "loss": "cross_entropy",
            "label_smoothing": 0, #trial.suggest_float("label_smoothing", 0.0, 0.2),
            "patience": 30,
            "min_delta": 0.0,
            "mode": "max",
        }

        # Sample scheduler-specific hyperparameters
        if hyperparams["scheduler"] == "step_lr":
            hyperparams["step_size"] = trial.suggest_int("step_size", 10, 50, step=10)
            hyperparams["gamma"] = trial.suggest_float("gamma", 0.1, 0.9)
        elif hyperparams["scheduler"] == "cosine":
            hyperparams["max_epochs"] = self.run_config["max_epochs"]
            hyperparams["eta_min"] = trial.suggest_float("eta_min", 1e-7, 1e-5, log=True)

        # Must set seed before building loaders to ensure reproducibility
        self.set_seed()

        tr_loader = data.build_loaders((self.Xtr, self.ytr), batch_size=hyperparams["batch_size"],
                               shuffle=False, weighted_sampler=True, seed=self.run_config.get("seed", 42))[0]
        val_loader = data.build_loaders((self.Xval, self.yval), batch_size=hyperparams["batch_size"],
                                        shuffle=True, seed=self.run_config.get("seed", 42))[0]

        model = FCModel(hyperparams["hidden_sizes"], dropout=hyperparams["dropout"])
        optimiser = build_optimiser(model, hyperparams)
        scheduler = build_scheduler(optimiser, hyperparams)
        criterion = build_loss(hyperparams)
        evaluator = evaluate_imbalanced_multiclass
        early_stopper = EarlyStopper(mode = hyperparams["mode"],
                                    patience = hyperparams["patience"],
                                    min_delta = hyperparams["min_delta"])
        checkpointer = ModelCheckpointer(dirpath = self.CHECKPOINT_DIR / self.run_config["experiment_name"],
                                        mode = hyperparams["mode"],
                                        min_delta= hyperparams["min_delta"],
                                        filename = f"best_model_run_{trial.number}.pt")

        results = train_one_run(model = model,
                                train_loader = tr_loader,
                                val_loader = val_loader,
                                optimiser= optimiser,
                                scheduler= scheduler,
                                criterion=criterion,
                                device=self.run_config["device"] if "device" in self.run_config else "cpu",
                                run_config= self.run_config,
                                evaluator = evaluator,
                                early_stopper = early_stopper,
                                checkpointer= checkpointer,
                                val_target = self.run_config["val_target"],
                                trial = trial)

        return results["best_val_metric"]

    def run(self, n_trials: int, n_jobs: int = 1, storage_url: Optional[str] = None, use_journal: bool = False, use_tpe: bool = False):
        """
        Run the Optuna hyperparameter optimization experiment.

        Args:
        -----
            n_trials (int): Number of trials to run (per process).
            n_jobs (int): Number of parallel jobs *within this process* (Optuna uses threads).
            storage_url (Optional[str]): If provided, overrides the default storage (e.g. a Postgres URL).
            use_journal (bool): If True and storage_url is None, use file-based JournalStorage
                (recommended for multi-process on a single machine / NFS). If False, uses SQLite.
            use_tpe (bool): If True, use the TPE sampler instead of Random sampler.
        Returns:
        --------
            None
        """

        # Put Optuna artifacts in a predictable location.
        optuna_dir = (self.ROOT_DIR / "optuna").resolve()
        optuna_dir.mkdir(parents=True, exist_ok=True)

        if storage_url is None:
            if use_journal:
                journal_path = optuna_dir / "optuna_journal.log"
                storage = optuna.storages.JournalStorage(
                    optuna.storages.JournalFileStorage(str(journal_path))
                )
                print("Optuna journal:", journal_path)
            else:
                db_path = optuna_dir / "optunadb.sqlite3"
                # RDBStorage allows passing SQLite connect args (e.g. timeout) explicitly.
                storage = optuna.storages.RDBStorage(
                    url=f"sqlite:///{db_path}",
                    engine_kwargs={"connect_args": {"timeout": 60}},
                )
                print("Optuna DB:", db_path)
        else:
            storage = storage_url
            print("Optuna storage URL:", storage_url)

        # Helpful for debugging where the process is running from.
        print("CWD:", Path.cwd().resolve())
        print("PID:", os.getpid())

        if use_tpe:
            sampler = optuna.samplers.TPESampler(n_startup_trials=int(n_trials * 0.5), seed=self.run_config.get("seed", None))
        else:
            sampler = optuna.samplers.RandomSampler(seed=self.run_config.get("seed", None))

        study = optuna.create_study(
            direction="maximize",
            study_name=self.run_config["experiment_name"],
            sampler=sampler,
            pruner=optuna.pruners.MedianPruner(),
            storage=storage,
            load_if_exists=True,
        )

        # NOTE: n_jobs uses threads (not processes).
        study.optimize(self.objective, n_trials=n_trials, n_jobs=n_jobs)

        trial = study.best_trial
        print(f"Best trial: Trial {trial.number}")
        print(f"Weights saved to: {self.CHECKPOINT_DIR / self.run_config['experiment_name'] / f'best_model_run_{trial.number}.pt'}")

        print(f"  Value: {trial.value}")

        print("  Params: ")
        for key, value in trial.params.items():
            print(f"    {key}: {value}")
