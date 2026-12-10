"""
OFFLINE substitute for generate_niid_dirichlet.py (for smoke tests when MNIST cannot be downloaded).
Writes the same folder layout / .pt format FedGen expects, but with synthetic 28x28 "digits"
(class prototype + noise).  Use the real generator for experiments:
    cd data/Mnist && python generate_niid_dirichlet.py --n_class 10 --sampling_ratio 0.5 --alpha 0.1 --n_user 20
"""
import argparse, os
import numpy as np, torch

p = argparse.ArgumentParser()
p.add_argument("--n_user", type=int, default=20)
p.add_argument("--alpha", type=float, default=0.1)
p.add_argument("--ratio", type=float, default=0.5)
p.add_argument("--per_user", type=int, default=120)
a = p.parse_args()
rng = np.random.default_rng(42)
protos = rng.normal(0, 1, (10, 1, 28, 28)).astype(np.float32)

def make(labels):
    x = protos[labels] + 0.8 * rng.normal(0, 1, (len(labels), 1, 28, 28)).astype(np.float32)
    return torch.tensor(np.tanh(x), dtype=torch.float32), torch.tensor(labels, dtype=torch.int64)

prefix = f"u{a.n_user}c10-alpha{a.alpha}-ratio{a.ratio}"
tr = {'users': [], 'user_data': {}, 'num_samples': []}
te = {'users': [], 'user_data': {}, 'num_samples': []}
for u in range(a.n_user):
    props = rng.dirichlet(np.repeat(a.alpha, 10))
    ytr = rng.choice(10, a.per_user, p=props)
    yte = rng.choice(10, a.per_user // 4, p=props)
    name = 'f_{0:05d}'.format(u)
    for d, y in ((tr, ytr), (te, yte)):
        x, yy = make(y)
        d['users'].append(name); d['user_data'][name] = {'x': x, 'y': yy}; d['num_samples'].append(len(y))
for mode, d in (("train", tr), ("test", te)):
    path = os.path.join(prefix, mode); os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, mode + ".pt"), "wb") as f:
        torch.save(d, f)
print("wrote", prefix)
