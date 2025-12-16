import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.append(ROOT)

from experiments.hyperp_search import OptunaExperiment

run_config = {
    "max_epochs": 100,
    "num_classes": 10,
    "dataset_name": "local",
    "val_size": 0.2,
    "val_target": "f1_macro",
    "experiment_name": "fc-tpesearch-determ-001",
    "seed": 42,
    "device": "mps"
}

experiment1 = OptunaExperiment(run_config)
# experiment1.run(n_trials=500, n_jobs=1, use_journal=True, use_tpe=True)
experiment1.determine_stable_best(num_to_test=10, num_repeats=10, use_journal=True)