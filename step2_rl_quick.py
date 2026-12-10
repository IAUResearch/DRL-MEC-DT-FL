# =============================================================================
# STEP 2 - short trial run of the reinforcement-learning part     (F5)
# 8 short trainings (2 seeds x 60 episodes), about 20-30 minutes.
# Only checks the pipeline; these numbers are NOT for the paper.
# Figures: rl/results_quick_v3/main/figures
# =============================================================================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # finds _spyder_tools.py
from _spyder_tools import check_packages, run_script

check_packages(["numpy", "torch", "matplotlib", "scipy"])
run_script("rl/experiments.py", ["--suite", "main", "--quick", "--workers", "1", "--out", "results_quick_v3"])
run_script("rl/plot.py", ["--results", "results_quick_v3"])
print("\nSTEP 2 OK - look at rl/results_quick_v3/main/figures, then go to step3_rl_experiments.py")
