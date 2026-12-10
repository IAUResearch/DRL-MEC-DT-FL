# =============================================================================
# STEP 4 - prepare a data set for federated learning      (F5, once per data set)
# MNIST and EMNIST are downloaded automatically (internet needed).
# For Severstal, download the Kaggle data first and write its folder below.
# =============================================================================

DATASET = "mnist"          # "mnist", "emnist" or "severstal"
KAGGLE_DIR = r"C:\data\severstal-steel-defect-detection"   # only for severstal: folder with train.csv and train_images

# =============================================================================
import os
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # finds _spyder_tools.py
from _spyder_tools import check_packages, run_script

check_packages(["numpy", "torch", "torchvision", "tqdm"])
if DATASET == "mnist":
    run_script("fl/data/Mnist/generate_niid_dirichlet.py",
               ["--n_class", 10, "--sampling_ratio", 0.5, "--alpha", 0.1, "--n_user", 20])
elif DATASET == "emnist":
    run_script("fl/data/EMnist/generate_niid_dirichlet.py",
               ["--n_class", 26, "--random_label", 0, "--sampling_ratio", 0.5, "--alpha", 0.1, "--n_user", 20])
elif DATASET == "severstal":
    check_packages(["pandas", "PIL"])
    if not os.path.isdir(KAGGLE_DIR):
        raise SystemExit("KAGGLE_DIR does not exist: " + KAGGLE_DIR)
    run_script("fl/data/Severstal/generate_niid_steel.py",
               ["--data_dir", KAGGLE_DIR, "--alpha", 0.1, "--sampling_ratio", 1.0, "--n_user", 20,
                "--max_per_class", 500])     # class-balanced subset (at most 500 images per defect class);
                # 20 clients so that selecting 10 per round is a real choice (as for MNIST/EMNIST)
else:
    raise SystemExit("DATASET must be mnist, emnist or severstal")
print("\nSTEP 4 OK - data set", DATASET, "is ready, go to step5_fl_experiments.py")
