# =============================================================================
# STEP 6 - accuracy of the Kalman prediction (Table 4 of the paper)    (F5)
# With GEOLIFE_DIR = None only the synthetic mobility patterns are evaluated.
# Figure: rl/dt_eval/plots, table printed in the console.
# =============================================================================

GEOLIFE_DIR = None        # e.g. r"C:\data\Geolife Trajectories 1.3\Data"

# =============================================================================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # finds _spyder_tools.py
from _spyder_tools import check_packages, run_script

check_packages(["numpy", "matplotlib"])
args = ["--patterns", "all"]
if GEOLIFE_DIR:
    args += ["--geolife_dir", GEOLIFE_DIR]
run_script("rl/dt_eval/mec_location_prediction.py", args)
print("\nSTEP 6 OK")
