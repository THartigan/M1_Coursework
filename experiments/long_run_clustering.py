import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.append(ROOT)

from experiments.hyperp_search import TripletOptunaExperiment

# config for CIFAR10
run_cfg = {
    "dataset_name": "CIFAR10",
    "val_size": 0.2,
    "input_size": [32, 32, 3],
    "experiment_name": "triplet_bounded_search_12",
    "device": "mps",
    "max_epochs": 80,
    "patience": 5,
    "seed": 42,
    "num_classes": 10
}

exp = TripletOptunaExperiment(run_cfg)

# run the search
exp.run(
    n_trials=400,
    n_jobs=1,
    use_tpe=True,
    use_journal=True,
    storage_url=None
)
