import optuna
import random
import numpy as np
import torch
import os
from typing import Optional

import data.data_handler as data_handler
from train.training import train_one_run, evaluate_imbalanced_multiclass, latent_space_model_trainer
from model.models import FCModel
from train.optimisers import build_optimiser, build_scheduler
from train.losses import build_loss, TripletLoss
from train.callbacks import EarlyStopper, ModelCheckpointer
from pathlib import Path
import shutil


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
        self.hyperparams_to_use = None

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
        print("Random seed set to:", self.seed)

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
        return data_handler.load_train_dataset(name=run_config["dataset_name"],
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
        if self.hyperparams_to_use is not None:
            hyperparams = self.hyperparams_to_use
            # Reconstruct hidden_sizes list if needed
            if "num_layers" in hyperparams:
                hyperparams["hidden_sizes"] = []
                for i in range(hyperparams["num_layers"]):
                    layer_size = hyperparams[f"layer_{i+1}_size"]
                    hyperparams["hidden_sizes"].append(layer_size)
            # Set unsearched hyperparameters to default values
            hyperparams["max_epochs"] = self.run_config["max_epochs"]
            hyperparams["loss"] = "cross_entropy"
            hyperparams["label_smoothing"] = 0.0
            hyperparams["patience"] = 30
            hyperparams["min_delta"] = 0.0
            hyperparams["mode"] = "max"
        else:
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

        tr_loader = data_handler.build_loaders((self.Xtr, self.ytr), batch_size=hyperparams["batch_size"],
                               shuffle=False, weighted_sampler=True, seed=self.seed)
        val_loader = data_handler.build_loaders((self.Xval, self.yval), batch_size=hyperparams["batch_size"],
                                        shuffle=True, seed=self.seed)

        model = FCModel(hyperparams["hidden_sizes"], dropout=hyperparams["dropout"])
        optimiser = build_optimiser(model, hyperparams)
        scheduler = build_scheduler(optimiser, hyperparams)
        criterion = build_loss(hyperparams)
        evaluator = evaluate_imbalanced_multiclass
        early_stopper = EarlyStopper(mode = hyperparams["mode"],
                                    patience = hyperparams["patience"],
                                    min_delta = hyperparams["min_delta"])
        if self.dir_suffix is not None:
            dirpath = self.CHECKPOINT_DIR / self.run_config["experiment_name"] / self.dir_suffix
            if not dirpath.exists():
                dirpath.mkdir(parents=True, exist_ok=True)
        else:
            dirpath = self.CHECKPOINT_DIR / self.run_config["experiment_name"]

        if self.trial_name_suffix is not None:
            filename = f"best_model_run_{trial.number}_{self.trial_name_suffix}.pt"
        else:
            filename = f"best_model_run_{trial.number}.pt"

        # make sure run_config correctly tracks current seed for reproducibility
        current_run_config = self.run_config.copy()
        current_run_config["seed"] = self.seed

        checkpointer = ModelCheckpointer(dirpath = dirpath,
                                        mode = hyperparams["mode"],
                                        min_delta= hyperparams["min_delta"],
                                        filename = filename,
                                        hyperparameters= hyperparams,
                                        run_config= current_run_config)

        # Check if the model file already exists to skip training
        if checkpointer.best_path.exists(): # type: ignore
            print(f"Trial {trial.number}: Model already exists at {checkpointer.best_path}, skipping training.")
            checkpoint = torch.load(checkpointer.best_path, weights_only=False) # type: ignore
            val_metrics = checkpoint['extra']['best_full_metrics']
            if self.run_config["val_target"] == "f1_macro":
                return val_metrics.macro_f1
            elif self.run_config["val_target"] == "accuracy":
                return val_metrics.accuracy
            elif self.run_config["val_target"] == "loss":
                return val_metrics.loss
            elif self.run_config["val_target"] == "balanced_accuracy":
                return val_metrics.balanced_accuracy
            else:
                raise ValueError(f"Unknown val_target: {self.run_config['val_target']}")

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

    def run(self, n_trials: int, n_jobs: int = 1, storage_url: Optional[str] = None, use_journal: bool = True, use_tpe: bool = False):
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

        self.dir_suffix = None
        self.hyperparams_to_use = None
        self.trial_name_suffix = None
        self.seed = self.run_config.get("seed", 42)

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
            sampler = optuna.samplers.TPESampler(n_startup_trials=int(n_trials * 0.5), seed=self.seed)
        else:
            sampler = optuna.samplers.RandomSampler(seed=self.seed)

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

    def check_reproducibility(self, hyperparams: dict, run_config: dict, use_journal: bool = True, storage_url: Optional[str] = None) -> tuple[optuna.trial.FrozenTrial, Path]:
        """
        Check reproducibility of a given trial by re-running it with the same hyperparameters.

        Args:
        -----
            hyperparams (dict): Hyperparameters to use for the trial.
            run_config (dict): Run configuration for the experiment.
            use_journal (bool): If True and storage_url is None, use file-based JournalStorage
                (recommended for multi-process on a single machine / NFS). If False, uses SQLite.
            storage_url (Optional[str]): If provided, overrides the default storage (e.g. a Postgres URL).

        Returns:
        --------
            optuna.trial.FrozenTrial: The re-run trial object.
        """

        self.dir_suffix = "retrain"
        self.trial_name_suffix = None
        self.seed = run_config["seed"]

        if storage_url is None:
            if use_journal:
                journal_path = (self.ROOT_DIR / "optuna" / "optuna_journal.log").resolve()
                storage = optuna.storages.JournalStorage(
                    optuna.storages.JournalFileStorage(str(journal_path))
                )
            else:
                db_path = (self.ROOT_DIR / "optuna" / "optunadb.sqlite3").resolve()
                storage = optuna.storages.RDBStorage(
                    url=f"sqlite:///{db_path}",
                    engine_kwargs={"connect_args": {"timeout": 60}},
                )
        else:
            storage = storage_url

        study = optuna.load_study(
            study_name=self.run_config["experiment_name"],
            storage=storage,
        )

        self.hyperparams_to_use = hyperparams
        self.run_config = run_config

        retry_study = optuna.create_study(
            direction="maximize",
            study_name=f"{self.run_config['experiment_name']}_reproducibility",
            storage=storage,
            load_if_exists=True,
            pruner=optuna.pruners.NopPruner()
        )

        trial = retry_study.ask()

        self.loss_tracking = []
        value = self.objective(trial)
        retry_study.tell(trial, value)
        original_retrained_model_path = self.CHECKPOINT_DIR / self.run_config["experiment_name"] / "retrain" / f"best_model_run_{trial.number}.pt"

        # Copy the retrained model to a new file for clarity
        dest_model_path = self.ROOT_DIR / f"best_model_retrained_q2.pt"
        shutil.copyfile(original_retrained_model_path, dest_model_path)

        return retry_study.trials[-1], dest_model_path


    def determine_stable_best(self, num_to_test: int = 10, num_repeats: int = 10, storage_url: Optional[str] = None, use_journal: bool = True) -> tuple[Path, optuna.trial.FrozenTrial]:
        """
        Determine the most stable best trial by re-running the best trials multiple times.
        Takes the top `num_to_test` trials from the original study and re-runs each trial
        `num_repeats` times, collecting the validation metrics.
        Collects statistics on the results to identify the most stable best trial.
        Uses the "judge metric" defined as the lower bound of the 95% confidence interval
        around the mean validation metric to rank stability.
        Saves raw and processed results to .npz files.
        Saves the most stable best model to a dedicated file.
        Returns the raw and processed results along with the path to the most stable best model.

        Args:
        -----
            num_to_test (int): Number of top trials to test for stability.
            num_repeats (int): Number of times to re-run each trial.
            storage_url (Optional[str]): If provided, overrides the default storage (e.g. a Postgres URL).
            use_journal (bool): If True and storage_url is None, use file-based JournalStorage
                (recommended for multi-process on a single machine / NFS). If False, uses SQLite.

        Returns:
        --------
            tuple: (stability_results, processed_results, dest_model_path)
                stability_results (dict): Raw validation metrics for each trial and repeat.
                processed_results (dict): Processed statistics for each trial.
                dest_model_path (Path): Path to the most stable best model file.
        """

        self.dir_suffix = "stability_tests"
        self.seed = self.run_config.get("seed", 42)

        if storage_url is None:
            if use_journal:
                journal_path = (self.ROOT_DIR / "optuna" / "optuna_journal.log").resolve()
                storage = optuna.storages.JournalStorage(
                    optuna.storages.JournalFileStorage(str(journal_path))
                )
            else:
                db_path = (self.ROOT_DIR / "optuna" / "optunadb.sqlite3").resolve()
                storage = optuna.storages.RDBStorage(
                    url=f"sqlite:///{db_path}",
                    engine_kwargs={"connect_args": {"timeout": 60}},
                )
        else:
            storage = storage_url

        study = optuna.load_study(
            study_name=self.run_config["experiment_name"],
            storage=storage,
        )

        retries_study = optuna.create_study(
            direction="maximize",
            study_name=f"{self.run_config['experiment_name']}_stability_test",
            pruner=optuna.pruners.NopPruner(),
            storage=storage,
            load_if_exists=True,
        )

        sorted_trials = sorted(study.trials, key=lambda t: t.value if t.value is not None else -np.inf, reverse=True)
        top_trials = sorted_trials[:num_to_test]

        stability_results = {}

        start_seed = self.seed
        print(f"Starting stability tests from seed: {start_seed}")

        # Check to see if the results have already been generated
        stability_path = self.ROOT_DIR / "optuna" / f"{self.run_config['experiment_name']}_stability_results.npz"
        processed_path = self.ROOT_DIR / "optuna" / f"{self.run_config['experiment_name']}_processed_stability_results.npz"
        if stability_path.exists() and processed_path.exists():
            print(f"Stability results already exist at: {stability_path} and {processed_path}, loading existing results.")
            stability_results = np.load(stability_path, allow_pickle=True)
            stability_results = {key: stability_results[key].tolist() for key in stability_results.files}
            processed_results = np.load(processed_path, allow_pickle=True)
            processed_results = {key: processed_results[key].item() for key in processed_results.files}
        else:
            print("No existing stability results found, proceeding with stability tests.")
            j = 0
            for load_trial in top_trials:
                run_seed = start_seed
                self.hyperparams_to_use = load_trial.params
                trial_values = []
                for i in range(num_repeats):
                    self.trial_name_suffix = f"stability_{load_trial.number}_{i+1}"

                    # Just evaluate models if they already exist
                    model_path = self.CHECKPOINT_DIR / self.run_config["experiment_name"] / self.dir_suffix / f"best_model_run_{j}_stability_{load_trial.number}_{i+1}.pt"
                    if model_path.exists():
                        checkpoint = torch.load(model_path, weights_only=False)
                        val_metrics = checkpoint['extra']['best_full_metrics']
                        if self.run_config["val_target"] == "f1_macro":
                            value = val_metrics.macro_f1
                        elif self.run_config["val_target"] == "accuracy":
                            value = val_metrics.accuracy
                        elif self.run_config["val_target"] == "loss":
                            value = val_metrics.loss
                        elif self.run_config["val_target"] == "balanced_accuracy":
                            value = val_metrics.balanced_accuracy
                        else:
                            raise ValueError(f"Unknown val_target: {self.run_config['val_target']}")
                        trial_values.append(value)
                    else:
                        # print(f"Model at: {model_path} does not exist, proceeding to run trial.")
                        trial = retries_study.ask()
                        self.seed = run_seed
                        trial.set_user_attr("reproduced_from", load_trial.number)
                        trial.set_user_attr("reproduce_seed", run_seed)

                        try:
                            self.seed = run_seed
                            value = self.objective(trial)
                        except optuna.TrialPruned:
                            retries_study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                            continue
                        retries_study.tell(trial, value)
                        trial_values.append(value)

                    run_seed += 1
                    j += 1
                stability_results[str(load_trial.number)] = trial_values

            processed_results = {}

            for trial_num, values in stability_results.items():
                mean_val = np.mean(values)
                std_val = np.std(values)
                mean_std_error = std_val / np.sqrt(len(values))
                error_on_std = np.std(values) / np.sqrt(2 * (len(values) - 1))
                print(f"Trial {trial_num}: Mean Value = {mean_val:.4f} ± {mean_std_error:.4f}, Std Dev = {std_val:.4f} ± {error_on_std:.4f} over {len(values)} runs")
                processed_trial_results = {
                    'mean': mean_val,
                    'std_dev': std_val,
                    'mean_std_error': mean_std_error,
                    'error_on_std': error_on_std,
                    'num_runs': len(values),
                    'judge_metric': mean_val - 1.96 * mean_std_error, # 95% CI lower bound
                }
                processed_results[str(trial_num)] = processed_trial_results

            # store stability_results and processed_results as npz files
            stability_path = self.ROOT_DIR / "optuna" / f"{self.run_config['experiment_name']}_stability_results.npz"
            processed_path = self.ROOT_DIR / "optuna" / f"{self.run_config['experiment_name']}_processed_stability_results.npz"
            if not stability_path.parent.exists():
                stability_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(stability_path, **stability_results)
            np.savez(processed_path, **processed_results)
            print(f"Saved raw stability results to: {stability_path}")
            print(f"Saved processed results to: {processed_path}")

        print("A)")
        print(processed_results)
        best_hyperp_set = max(processed_results.items(), key=lambda x: x[1]['judge_metric'])
        print(f"Most stable best hyperparameter set: {best_hyperp_set[0]} with Judge Metric = {best_hyperp_set[1]['judge_metric']:.4f}")

        # Take the median run as representative
        best_trial_values = stability_results[best_hyperp_set[0]]
        median_index = np.argsort(best_trial_values)[len(best_trial_values) // 2]

        stability_run_number = median_index + list(stability_results.keys()).index(best_hyperp_set[0]) * num_repeats
        print("stability run number:", stability_run_number)
        # Copy the corresponding model to a dedicated best_model_run file
        source_model_path = self.CHECKPOINT_DIR / self.run_config["experiment_name"] / self.dir_suffix / f"best_model_run_{stability_run_number}_stability_{best_hyperp_set[0]}_{median_index+1}.pt"
        print(f"Source model path for most stable best trial: {source_model_path}")
        dest_model_path = self.ROOT_DIR / f"best_model_q1.pt"
        if source_model_path.exists():
            shutil.copyfile(source_model_path, dest_model_path)
            print(f"Copied most stable best model to: {dest_model_path}")

        # optuna_experiment_name = f"{self.run_config['experiment_name']}_stability_test"

        best_trial = retries_study.trials[stability_run_number]

        return dest_model_path, best_trial

    def already_ran(self, model_saved_path: Path) -> bool:
        """
        Check if an experiment with this name has already been run by seeing if its root directory model exists.
        Args:
        -----
            model_saved_path (Path): Path to the model file to check.
        Returns:
        --------
            bool: True if the model file exists, False otherwise.
        """
        return model_saved_path.exists()

class TripletOptunaExperiment:
    """
    Optuna experiment tailored for triplet/latent-space training using
    latent_space_model_trainer.
    """

    def __init__(self, run_config: dict, hyperparams: Optional[dict] = None):
        self.seed = run_config.get("seed", 42)
        self.run_config = run_config
        self.Xtr, self.ytr, self.Xval, self.yval = self.load_data(run_config)

        self.ROOT_DIR = Path(__file__).parent.parent
        self.CHECKPOINT_DIR = self.ROOT_DIR / "checkpoints"
        self.CHECKPOINT_DIR.mkdir(exist_ok=True)
        self.hyperparams_to_use = hyperparams

    def set_seed(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)

    def load_data(self, run_config: dict):
        return data_handler.load_train_dataset(name=run_config["dataset_name"],
                                               val_size=run_config.get("val_size", 0.2))

    def sample_hidden_sizes(self, trial: optuna.Trial) -> list[int]:
        num_layers = trial.suggest_int("num_layers", 1, 4)
        hidden_sizes = []
        for i in range(num_layers):
            layer_size = trial.suggest_categorical(f"layer_{i+1}_size", [32, 64, 128, 256, 512])
            hidden_sizes.append(layer_size)
        return hidden_sizes

    def compute_knn_accuracy(self,
                             model: torch.nn.Module,
                             data_loader: torch.utils.data.DataLoader,
                             device: str,
                             k: int = 5) -> float:
        """
        Compute leave-one-out k-NN accuracy on embeddings produced by `model`.
        Assumes model(x) returns embeddings directly.
        """
        model.eval()
        embeds: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        with torch.no_grad():
            for batch_x, batch_y in data_loader:
                batch_x = batch_x.to(device)
                emb = model(batch_x)
                if isinstance(emb, (tuple, list)):
                    emb = emb[0]
                embeds.append(emb.cpu())
                labels.append(batch_y)
        emb_mat = torch.cat(embeds)
        lbl_vec = torch.cat(labels)
        # Pairwise distances (leave-one-out)
        dists = torch.cdist(emb_mat, emb_mat)
        knn_idx = torch.topk(dists, k + 1, largest=False).indices[:, 1:]
        neigh_labels = lbl_vec[knn_idx]
        preds, _ = torch.mode(neigh_labels, dim=1)
        acc = (preds == lbl_vec).float().mean().item()
        return acc

    def objective(self, trial: optuna.Trial) -> float:
        if self.hyperparams_to_use is not None:
            hyperparams = self.hyperparams_to_use
            # Reconstruct hidden_sizes list if needed
            if "num_layers" in hyperparams:
                hyperparams["hidden_sizes"] = []
                for i in range(hyperparams["num_layers"]):
                    layer_size = hyperparams[f"layer_{i+1}_size"]
                    hyperparams["hidden_sizes"].append(layer_size)
            # Set unsearched hyperparameters to default values
            hyperparams["max_epochs"] = self.run_config.get("max_epochs", 30)
            hyperparams["patience"] = self.run_config.get("patience", 10)
        else:
            hyperparams = {
                "batch_size": trial.suggest_categorical("batch_size", [200]),
                "lr": trial.suggest_float("lr", 5e-6, 1e-2, log=True),
                "optimiser": trial.suggest_categorical("optimiser", ["adamw"]),
                "weight_decay": trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True),
                "hidden_sizes": self.sample_hidden_sizes(trial),
                "dropout": trial.suggest_float("dropout", 0.0, 0.3),
                "scheduler": trial.suggest_categorical("scheduler", ["none"]),
                "lr_scheduler": None,  # populated below for build_scheduler compatibility
                "triplet_alpha": trial.suggest_float("triplet_alpha", 0.1, 15, log=False),
                "loss": trial.suggest_categorical("loss", ["bounded_triplet"]),
                "latent_radius": 10.0,
                "latent_penalty_weight": trial.suggest_float("latent_penalty_weight", 0.1, 2, log=True),
                "latent_l2_normalize": trial.suggest_categorical("latent_l2_normalize", [False]),
                "embedding_dim": trial.suggest_categorical("embedding_dim", [2]),
                "classes_per_batch": trial.suggest_categorical("classes_per_batch", [10]),
                "max_epochs": self.run_config.get("max_epochs", 30),
                "patience": self.run_config.get("patience", 10),
            }

        # ensure reproducibility
        self.set_seed()

        tr_loader = data_handler.build_triplet_loader((self.Xtr, self.ytr),
                                                      batch_size=hyperparams["batch_size"],
                                                      classes_per_batch=hyperparams["classes_per_batch"],
                                                      seed=self.seed)
        val_loader = data_handler.build_triplet_loader((self.Xval, self.yval),
                                                       batch_size=hyperparams["batch_size"],
                                                       classes_per_batch=hyperparams["classes_per_batch"],
                                                       seed=self.seed + 1)

        model = FCModel(hidden_sizes=hyperparams["hidden_sizes"],
                        input_size=self.run_config.get("input_size", [28, 28, 1]),
                        output_size=hyperparams["embedding_dim"],
                        dropout=hyperparams["dropout"])

        optimiser = build_optimiser(model, hyperparams)
        if hyperparams["scheduler"] == "none":
            scheduler = None
        else:
            hyperparams["lr_scheduler"] = hyperparams["scheduler"]
            scheduler = build_scheduler(optimiser, hyperparams)
        criterion = build_loss(hyperparams)

        current_run_config = self.run_config.copy()
        current_run_config["seed"] = self.seed
        current_run_config["max_epochs"] = hyperparams["max_epochs"]

        early_stopper = EarlyStopper(mode="min",
                                     patience=hyperparams["patience"],
                                     min_delta=0.0)

        dirpath = self.CHECKPOINT_DIR / self.run_config["experiment_name"]
        dirpath.mkdir(parents=True, exist_ok=True)
        filename = f"best_triplet_run_{trial.number}.pt"
        checkpointer = ModelCheckpointer(dirpath=dirpath,
                                         filename=filename,
                                         mode="min",
                                         hyperparameters=hyperparams,
                                         run_config=current_run_config)

        results = latent_space_model_trainer(model=model,
                                             train_loader=tr_loader,
                                             val_loader=val_loader,
                                             optimiser=optimiser,
                                             scheduler=scheduler,
                                             criterion=criterion,
                                             device=self.run_config.get("device", "cpu"),
                                             run_config=current_run_config,
                                             early_stopper=early_stopper,
                                             checkpointer=checkpointer,
                                             val_target="loss",
                                             trial=trial)

        # Evaluate k-NN accuracy on the best checkpoint (early-stopped) if available.
        best_ckpt_path = results.get("best_checkpoint_path")
        if best_ckpt_path is not None and Path(best_ckpt_path).exists():
            eval_model = FCModel(hidden_sizes=hyperparams["hidden_sizes"],
                                 input_size=self.run_config.get("input_size", [28, 28, 1]),
                                 output_size=hyperparams["embedding_dim"],
                                 dropout=hyperparams["dropout"])
            checkpoint = torch.load(best_ckpt_path, map_location=self.run_config.get("device", "cpu"), weights_only=False)
            eval_model.load_state_dict(checkpoint["model_state_dict"])
        else:
            eval_model = model
        eval_model.to(self.run_config.get("device", "cpu"))

        # Evaluate k-NN accuracy on validation set embeddings
        eval_loader = data_handler.build_loaders((self.Xval, self.yval),
                                                 batch_size=hyperparams["batch_size"],
                                                 shuffle=False,
                                                 seed=self.seed)
        knn_acc = self.compute_knn_accuracy(eval_model,
                                            eval_loader,
                                            device=self.run_config.get("device", "cpu"),
                                            k=10)

        # Report to Optuna
        trial.report(knn_acc, step=hyperparams["max_epochs"])
        return knn_acc

    def run(self, n_trials: int, n_jobs: int = 1, storage_url: Optional[str] = None, use_journal: bool = True, use_tpe: bool = False):
        """
        Run the Optuna hyperparameter optimization for triplet training.
        """
        self.seed = self.run_config.get("seed", 42)

        optuna_dir = (self.ROOT_DIR / "optuna").resolve()
        optuna_dir.mkdir(parents=True, exist_ok=True)

        if storage_url is None:
            if use_journal:
                journal_path = optuna_dir / "optuna_journal_triplet.log"
                storage = optuna.storages.JournalStorage(
                    optuna.storages.JournalFileStorage(str(journal_path))
                )
                print("Optuna journal:", journal_path)
            else:
                db_path = optuna_dir / "optuna_triplet.sqlite3"
                storage = optuna.storages.RDBStorage(
                    url=f"sqlite:///{db_path}",
                    engine_kwargs={"connect_args": {"timeout": 60}},
                )
                print("Optuna DB:", db_path)
        else:
            storage = storage_url
            print("Optuna storage URL:", storage_url)

        print("CWD:", Path.cwd().resolve())
        print("PID:", os.getpid())

        sampler = optuna.samplers.TPESampler(seed=self.seed, n_startup_trials=int(n_trials*0.8)) if use_tpe else optuna.samplers.RandomSampler(seed=self.seed)

        study = optuna.create_study(
            direction="maximize",
            study_name=self.run_config["experiment_name"],
            sampler=sampler,
            pruner=optuna.pruners.NopPruner(),
            storage=storage,
            load_if_exists=True,
        )

        study.optimize(self.objective, n_trials=n_trials, n_jobs=n_jobs)

        trial = study.best_trial
        print(f"Best trial: Trial {trial.number}")
        print(f"Weights saved to: {self.CHECKPOINT_DIR / self.run_config['experiment_name'] / f'best_triplet_run_{trial.number}.pt'}")
        print(f"  Value (kNN acc): {trial.value}")
        print("  Params: ")
        for key, value in trial.params.items():
            print(f"    {key}: {value}")

    def already_ran(self, model_saved_path: Path) -> bool:
        """
        Check if an experiment with this name has already been run by seeing if its root directory model exists.
        Args:
        -----
            model_saved_path (Path): Path to the model file to check.
        Returns:
        --------
            bool: True if the model file exists, False otherwise.
        """
        return model_saved_path.exists()

    def copy_best_to_root(self, use_journal: bool = True, new_name: str = "best_triplet_model.pt") -> None:
        """
        Copy the best triplet model checkpoint to the root directory for easy access.
        Args:
        -----
            use_journal (bool): If True, uses journal storage to locate the best trial.
        Returns:
        --------
            None
        """

        if use_journal:
            journal_path = (self.ROOT_DIR / "optuna" / "optuna_journal_triplet.log").resolve()
            storage = optuna.storages.JournalStorage(
                optuna.storages.JournalFileStorage(str(journal_path))
            )
        else:
            db_path = (self.ROOT_DIR / "optuna" / "optuna_triplet.sqlite3").resolve()
            storage = optuna.storages.RDBStorage(
                url=f"sqlite:///{db_path}",
                engine_kwargs={"connect_args": {"timeout": 60}},
            )

        study = optuna.load_study(
            study_name=self.run_config["experiment_name"],
            storage=storage,
        )

        best_trial = study.best_trial
        source_path = self.CHECKPOINT_DIR / self.run_config["experiment_name"] / f"best_triplet_run_{best_trial.number}.pt"
        dest_path = self.ROOT_DIR / f"{new_name}"
        shutil.copyfile(source_path, dest_path)
        print(f"Copied best triplet model from {source_path} to {dest_path}")
