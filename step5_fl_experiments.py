# =============================================================================
# STEP 5 - federated-learning experiments                  (F5)
# Needs: step 3 ("main" and "ablation" groups finished) and step 4 for the chosen data set.
# Results: fl/results/<DATASET>, figure fl/results/<DATASET>/fl_compare.png,
# table printed at the end of the console (accuracy, balanced accuracy, rounds to the target).
# Finished runs are skipped: if it stops, press F5 again and it continues.
# =============================================================================

DATASET = "mnist"                       # "mnist", "emnist" or "severstal"
SELECTIONS = ["random", "predict", "reliable", "oracle"]   # "reliable" is the proposed one

# settings per data set (Severstal is much heavier: smaller model, fewer rounds and repeats)
# v3.3: 5 repeats for MNIST/EMNIST (finished seeds 0-2 are skipped, only seeds 3 and 4 run);
#       FedSGD removed (it does not learn in 100 rounds); Severstal with 20 clients, 50 rounds, 3 repeats
SETTINGS = {
    #             model        batch  lr     rounds repeats eval-batch  balanced loss  algorithms                       target acc.
    "mnist":     ("cnn",        32,   0.01,  100,   5,      256,        False,         ["FedProx", "FedAvg"],           0.85),
    "emnist":    ("cnn",        32,   0.01,  100,   5,      256,        False,         ["FedProx", "FedAvg"],           0.55),
    "severstal": ("resnet18",   16,   0.001, 50,    3,      32,         True,          ["FedProx"],                     0.4),
}

# controllers trained in step 3: name -> (group folder, file name)
CONTROLLERS = {"MATD3-DT": ("main", "MATD3-DT"),                  # proposed
               "MATD3-noDT": ("main", "MATD3-noDT"),              # without digital twin
               "MATD3-noUnc": ("ablation", "no-uncertainty")}     # twin without uncertainty

# =============================================================================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # finds _spyder_tools.py
from _spyder_tools import ROOT, check_packages, run_script

check_packages(["numpy", "torch", "matplotlib", "h5py"])
NAME = {"mnist": "Mnist-alpha0.1-ratio0.5", "emnist": "EMnist-alpha0.1-ratio0.5",
        "severstal": "Severstal-alpha0.1-ratio1.0-u20"}[DATASET]   # 20 clients, 10 selected per round
model, batch, lr, rounds, repeats, eval_batch, balanced, algorithms, target = SETTINGS[DATASET]
out = os.path.join("results", "severstal20" if DATASET == "severstal" else DATASET)   # new folder: old 10-client runs are not mixed in
first = list(CONTROLLERS)[0]
for ctrl, (group, name) in CONTROLLERS.items():
    ckpt = os.path.join(ROOT, "rl", "results_v3", group, name + "_seed0.pt")
    if not os.path.exists(ckpt):
        raise SystemExit("Controller not found: " + ckpt + "\nRun step 3 first.")
    for alg in algorithms:
        for sel in SELECTIONS:
            if ctrl != first and (sel != "reliable" or alg != "FedProx"):
                continue                # the other controllers: only FedProx + the proposed selection
            args = ["--dataset", NAME, "--model", model, "--batch_size", batch, "--learning_rate", lr,
                    "--algorithm", alg, "--num_glob_iters", rounds, "--times", repeats, "--test_batch", eval_batch,
                    "--mec", "--controller", "matd3", "--mec_ckpt", ckpt, "--select", sel, "--result_path", out]
            if balanced:
                args.append("--balanced_loss")
            run_script("fl/main.py", args)
run_script("fl/plot_fl.py", ["--runs", os.path.join(out, "*.h5"), "--out", os.path.join(out, "fl_compare.png"),
                             "--target", target])
print("\nSTEP 5 OK - see fl/" + out + "/fl_compare.png")
