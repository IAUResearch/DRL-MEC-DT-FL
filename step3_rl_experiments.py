# =============================================================================
# STEP 3 - reinforcement-learning experiments of the paper        (F5)
#
# Choose below which experiment groups to run. One training takes about 11 minutes,
# a group has 4 to 9 variants and every variant is trained SEEDS times:
#     "main" alone with 5 seeds  ->  20 trainings  ->  about 4 hours
#     everything                 ->  290 trainings ->  about 2-3 days
# You can stop at any time (Ctrl+C or the red square). When you press F5 again,
# finished trainings are skipped and the run continues where it stopped.
#
# FASTER: run this same file in several consoles at once (Consoles > New console, then F5 in each;
# 4 consoles on an 8-core CPU is about 4x faster). The consoles share the work automatically:
# every training is done by exactly one of them. When ALL consoles print "STEP 3 OK",
# press F5 once more in one console: nothing is trained again, only the figures are redrawn complete.
#
# Results and figures: rl/results_v3/<group>/figures  (curves.png, final.png, summary.md, significance.md)
# The trained controllers (.pt files in rl/results_v3/main) are needed in step 5.
# =============================================================================

GROUPS = ["main"]          # run "main" first. Later add the others, e.g.:
# GROUPS = ["main", "ablation", "speed", "telemetry", "agents", "battery", "horizon",
#           "deadline", "size", "weights"]
SEEDS = 5                  # independent repetitions (5 for the paper)
EPISODES = 300             # training episodes per run

# =============================================================================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # finds _spyder_tools.py
from _spyder_tools import check_packages, run_script

check_packages(["numpy", "torch", "matplotlib", "scipy"])
for g in GROUPS:
    run_script("rl/experiments.py", ["--suite", g, "--seeds", SEEDS, "--episodes", EPISODES,
                                     "--workers", "1", "--out", "results_v3"])
run_script("rl/plot.py", ["--results", "results_v3"])
print("\nSTEP 3 OK - figures in rl/results_v3/<group>/figures")
