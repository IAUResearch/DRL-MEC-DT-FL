# =============================================================================
# STEP 7 - pack the results for review                         (F5)
# Writes results_for_review.zip into this folder (only small files: .json .md .csv .png;
# the .pt controllers stay on the computer, step 5 needs them).
# =============================================================================
import os
import zipfile

root = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(root, "results_for_review.zip")
folders = [os.path.join(root, "rl", "results_v3"), os.path.join(root, "fl", "results"),
           os.path.join(root, "rl", "dt_eval", "plots")]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for src in folders:
        for d, _, files in os.walk(src):
            for f in files:
                if f.endswith((".json", ".md", ".csv", ".png", ".h5")):
                    p = os.path.join(d, f)
                    z.write(p, os.path.relpath(p, root))
print("saved", out, round(os.path.getsize(out) / 1e6, 1), "MB")
