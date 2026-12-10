# =============================================================================
# DIAGNOSIS - why is one Severstal round slow?        (F5, about 2-5 minutes)
# Close every other Spyder console first (nothing else may use the GPU).
# Send the whole console output.
# =============================================================================
import os, sys, time, types
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "fl"))
os.chdir(os.path.join(ROOT, "fl"))
import numpy as np
import torch

print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info()
    print(f"GPU memory free/total before: {free / 1e9:.2f} / {total / 1e9:.2f} GB")

def sync():
    if dev == "cuda":
        torch.cuda.synchronize()

def gpu_mem(tag):
    if dev == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"  [{tag}] GPU used by this program {torch.cuda.memory_reserved() / 1e9:.2f} GB, "
              f"free on card {free / 1e9:.2f} GB")

args = types.SimpleNamespace(dataset="Severstal-alpha0.1-ratio1.0-u20", model="resnet18", algorithm="FedProx",
                             batch_size=16, learning_rate=0.001, lr_decay=0.99, lamda=0.1, num_glob_iters=1,
                             local_epochs=20, K=1, num_users=10, result_path=os.path.join(ROOT, "fl", "diag_tmp"),
                             device=dev, test_batch=32, balanced_loss=True, mec=False)
from utils.model_utils import create_model
from FLAlgorithms.servers.serverFedProx import FedProx

t = time.time()
model = create_model(args.model, args.dataset, args.algorithm)
server = FedProx(args, model, 0)
sync(); print(f"1) loading data + creating {len(server.users)} clients: {time.time() - t:.1f} s")
print("   training images per client:", [u.train_samples for u in server.users])
print("   test images per client    :", [u.test_samples for u in server.users])
gpu_mem("after loading")

t = time.time(); server.send_parameters(); sync()
print(f"2) send global model to all clients: {time.time() - t:.2f} s")

t = time.time(); server.evaluate(save=False); sync()
print(f"3) evaluation on all test images: {time.time() - t:.1f} s")
gpu_mem("after evaluation")

u = max(server.users, key=lambda c: c.train_samples)
u.local_epochs = 1
t = time.time(); u.train(0); sync()
print(f"4a) one training step (first one, includes warm-up): {time.time() - t:.2f} s")
u.local_epochs = 20
t = time.time(); u.train(0); sync()
dt = time.time() - t
print(f"4b) 20 training steps of one client: {dt:.1f} s  ({dt / 20 * 1000:.0f} ms per step)")
gpu_mem("after training")

t = time.time()
x, y = next(iter(u.trainloader)); sync()
print(f"5) reading one batch from the data loader: {time.time() - t:.3f} s, batch shape {tuple(x.shape)}, dtype {x.dtype}")

server.selected_users = server.users
server._on_time = set(server.users)
t = time.time(); server.aggregate_parameters(); sync()
print(f"6) aggregation of 10 clients: {time.time() - t:.2f} s")

est = 3 + 10 * dt
print(f"\nEstimated time of one round (10 clients x 20 steps + evaluation): about {est:.0f} s")
print("DIAGNOSIS DONE - send everything above")
