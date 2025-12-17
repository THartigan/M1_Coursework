import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.append(ROOT)

from experiments.hyperp_search import TripletOptunaExperiment

# config for CIFAR10
run_cfg = {
    "dataset_name": "CIFAR10",      # or "local"
    "val_size": 0.2,
    "input_size": [32, 32, 3],      # use [28,28,1] for your local handwritten data
    "experiment_name": "triplet_bounded_search_12",
    "device": "mps",               # or "cpu"/"mps"
    "max_epochs": 80,
    "patience": 5,
    "seed": 42,
    "num_classes": 10
}

exp = TripletOptunaExperiment(run_cfg)

# run the search
exp.run(
    n_trials=400,      # adjust as needed
    n_jobs=1,         # Optuna threads per process
    use_tpe=True,     # TPE sampler (False for random)
    use_journal=True, # file-based journal storage
    storage_url=None  # keep None for local journal/sqlite
)
