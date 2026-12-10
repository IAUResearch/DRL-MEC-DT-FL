"""Helpers for the step*.py files: run a project script as if it was started from a terminal."""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def run_script(rel_path, args=(), cwd=None):
    """Run ROOT/rel_path with command-line arguments `args`, inside folder `cwd` (default: the script's folder)."""
    path = os.path.join(ROOT, rel_path)
    folder = os.path.join(ROOT, cwd) if cwd else os.path.dirname(path)
    old_argv, old_cwd, old_path = sys.argv[:], os.getcwd(), sys.path[:]
    sys.argv = [path] + [str(a) for a in args]
    sys.path.insert(0, os.path.dirname(path))
    os.chdir(folder)
    print("\n>>> python", os.path.relpath(path, ROOT), " ".join(str(a) for a in args), flush=True)
    try:
        runpy.run_path(path, run_name="__main__")
        return True
    except SystemExit as e:              # scripts that call sys.exit()
        return e.code in (None, 0)
    finally:
        sys.argv, sys.path[:] = old_argv, old_path
        os.chdir(old_cwd)
        for name in ("env", "agents", "baselines", "train", "experiments", "plot", "tests", "mec_fl"):
            sys.modules.pop(name, None)  # the next script loads fresh copies


def check_packages(names):
    """Stops with a clear message if a required library is missing."""
    import importlib
    missing = []
    for n in names:
        try:
            importlib.import_module(n)
        except ImportError:
            missing.append(n)
    if missing:
        raise SystemExit("These libraries are not installed: " + ", ".join(missing) +
                         "\nInstall them in the Anaconda Prompt with:  pip install " + " ".join(
                             {"sklearn": "scikit-learn", "PIL": "pillow"}.get(m, m) for m in missing))
