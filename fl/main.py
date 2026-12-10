"""
Federated learning (FedAvg / FedProx / FedSGD), optionally on the mobile-edge network of ../rl with
digital-twin based participant selection.

Plain FL (no network model, uniform random clients):
    python main.py --dataset Mnist-alpha0.1-ratio0.5 --algorithm FedProx --num_glob_iters 100

FL on the MEC network, proposed selection, controller = trained MATD3 actors:
    python main.py --dataset Mnist-alpha0.1-ratio0.5 --algorithm FedProx --mec \
        --controller matd3 --mec_ckpt ../rl/results/main/MATD3-DT_seed0.pt --select reliable

Run from inside the fl/ folder. Results are written to results/<run name>.h5 (see plot_fl.py).
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from FLAlgorithms.servers.serveravg import FedAvg            # noqa: E402
from FLAlgorithms.servers.serverFedProx import FedProx        # noqa: E402
from FLAlgorithms.servers.serversgd import FedSGD             # noqa: E402
from utils.model_utils import create_model, get_log_path      # noqa: E402

SERVERS = {"FedAvg": FedAvg, "FedProx": FedProx, "FedSGD": FedSGD}


def run_job(args, i):
    torch.manual_seed(i)
    np.random.seed(i)
    print("\n\n=========== run {} / {} ===========".format(i + 1, args.times))
    done = os.path.join(args.result_path, get_log_path(args, args.algorithm, i) + ".h5")
    if os.path.exists(done):                     # finished earlier -> skip (runs can be resumed)
        print("already done, skipped:", done)
        return
    free_gpu()
    model = create_model(args.model, args.dataset, args.algorithm)
    server = SERVERS[args.algorithm](args, model, i)
    server.train(args)
    del server, model
    free_gpu()


def free_gpu():
    """Give the GPU memory of earlier runs back (Spyder keeps one Python process for many runs)."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="Mnist-alpha0.1-ratio0.5")
    p.add_argument("--model", default="cnn")
    p.add_argument("--algorithm", default="FedProx", choices=list(SERVERS))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--learning_rate", type=float, default=0.01)
    p.add_argument("--lr_decay", type=float, default=0.99, help="learning-rate decay per round")
    p.add_argument("--lamda", type=float, default=0.1, help="FedProx proximal coefficient")
    p.add_argument("--num_glob_iters", type=int, default=100, help="communication rounds")
    p.add_argument("--local_epochs", type=int, default=20, help="local steps = local_epochs x K mini-batches")
    p.add_argument("--K", type=int, default=1, help="mini-batches per local epoch")
    p.add_argument("--num_users", type=int, default=10, help="clients selected per round")
    p.add_argument("--times", type=int, default=3, help="independent repetitions (seeds 0..times-1)")
    p.add_argument("--result_path", default="results")
    p.add_argument("--test_batch", type=int, default=256, help="batch size of the evaluation (smaller = less GPU memory)")
    p.add_argument("--balanced_loss", action="store_true", help="class-balanced loss from each client's own labels")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="auto = GPU if available")
    # ---- MEC network and digital-twin selection
    p.add_argument("--mec", action="store_true", help="simulate the MEC network (deadlines, stragglers)")
    p.add_argument("--controller", default="matd3", choices=["matd3", "greedy", "local", "random"],
                   help="who takes the offloading / resource decisions")
    p.add_argument("--mec_ckpt", default=None, help=".pt checkpoint written by rl/train.py (for --controller matd3)")
    p.add_argument("--twin", default=None, choices=["on", "mean", "off"],
                   help="digital twin; default = the setting stored in the checkpoint (or 'on')")
    p.add_argument("--select", default="reliable", choices=["random", "predict", "reliable", "oracle"])
    p.add_argument("--fairness", type=float, default=0.5, help="exponent of the participation-fairness term")
    p.add_argument("--no_epoch_scaling", action="store_true", help="do not scale local epochs with the data fraction")
    p.add_argument("--model_mbit", type=float, default=6.0, help="size of one model update [Mbit]")
    p.add_argument("--upload_budget", type=float, default=1.0, help="time allowed for the model upload [s]")
    p.add_argument("--mec_seed", type=int, default=0)
    args = p.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.mec and args.controller != "matd3" and args.twin is None:
        args.twin = "on"
    print("=" * 70)
    for k, v in sorted(vars(args).items()):
        print("{:18s}: {}".format(k, v))
    print("=" * 70)
    for i in range(args.times):
        run_job(args, i)
    print("Finished.")
