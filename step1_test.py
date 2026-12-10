# =============================================================================
# STEP 1 - check that everything works          (open in Spyder and press F5)
# about 1-2 minutes; the console must end with  "ALL TESTS PASSED"
# =============================================================================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # finds _spyder_tools.py
from _spyder_tools import check_packages, run_script

check_packages(["numpy", "torch", "matplotlib", "scipy", "h5py"])
ok = run_script("rl/tests.py")
print("\nSTEP 1 OK - go to step2_rl_quick.py" if ok else "\nSTEP 1 FAILED - send the console output")
