import copy
import os

import h5py
import numpy as np
import torch

from utils.model_utils import get_log_path, METRICS

MEC_METRICS = ['mec_on_time', 'mec_aggregated', 'mec_energy', 'mec_latency', 'mec_epochs', 'mec_pred_error']


class Server:
    """Common part of FedAvg / FedProx / FedSGD, with optional MEC network + digital-twin client selection."""

    def __init__(self, args, model, seed):
        self.dataset = args.dataset
        self.num_glob_iters = args.num_glob_iters
        self.local_epochs = args.local_epochs
        self.batch_size = args.batch_size
        self.learning_rate = args.learning_rate
        self.total_train_samples = 0
        self.K = args.K
        self.device = torch.device(args.device)
        self.model = copy.deepcopy(model[0]).to(self.device)
        self.model_name = model[1]
        self.users = []
        self.selected_users = []
        self.num_users = args.num_users
        self.lamda = args.lamda
        self.algorithm = args.algorithm
        self.seed = seed
        self.metrics = {key: [] for key in METRICS}
        self.save_path = args.result_path
        os.makedirs(self.save_path, exist_ok=True)
        self.mec = None
        self.args = args

    def add_users(self, args, model, user_class):
        """Creates one client per user of the data set (users without training data are skipped)."""
        from utils.model_utils import read_data, read_user_data
        data = read_data(args.dataset)
        for i in range(len(data[0])):
            id, train_data, test_data = read_user_data(i, data, dataset=args.dataset)
            if len(train_data) == 0 or len(test_data) == 0:
                print("user", id, "has no training or test data - skipped")
                continue
            self.users.append(user_class(args, id, model, train_data, test_data))
            self.total_train_samples += self.users[-1].train_samples
        if not self.users:
            raise SystemExit("no usable users in data set " + args.dataset)

    # ------------------------------------------------------------------ MEC network
    def init_mec(self, args):
        """Call at the end of the subclass constructor (after the users were created)."""
        if not args.mec:
            return
        from mec_fl import FLMecWorld
        self.mec = FLMecWorld(len(self.users), controller=args.controller, ckpt=args.mec_ckpt, twin=args.twin,
                              seed=args.mec_seed + self.seed, fairness=args.fairness,
                              model_mbit=args.model_mbit, upload_budget=args.upload_budget)
        self.mec_select = args.select
        self.mec_scale_epochs = not args.no_epoch_scaling
        for k in MEC_METRICS:
            self.metrics[k] = []
        print("[MEC]", self.mec.describe(), "| selection:", self.mec_select)

    def select_users(self, round, num_users):
        """Chooses the participants of the round. With --mec, also runs one control period of the network and
        remembers which selected clients finished before their deadline (the others are stragglers)."""
        num_users = min(num_users, len(self.users))
        if self.mec is None:
            idx = np.random.choice(len(self.users), num_users, replace=False)
            self._on_time = {self.users[i] for i in idx}
            return [self.users[i] for i in idx]
        r = self.mec.round(num_users, self.mec_select)
        idx, ok = r["idx"], r["ok"]
        selected = [self.users[i] for i in idx]
        for u, b in zip(selected, r["beta"][idx]):
            u.local_epochs = max(1, int(np.ceil(b * self.local_epochs))) if self.mec_scale_epochs else self.local_epochs
        self._on_time = {u for u, o in zip(selected, ok) if o}
        m = self.metrics
        m['mec_on_time'].append(float(np.mean(ok)))
        m['mec_aggregated'].append(int(np.sum(ok)))
        m['mec_energy'].append(float(np.sum(r["E"][idx])))
        m['mec_latency'].append(float(np.mean(r["T"][idx])))
        m['mec_epochs'].append(float(np.mean([u.local_epochs for u in selected])))
        m['mec_pred_error'].append(float(np.mean(np.abs(r["p_hat"] - r["on_time"]))))
        print("[MEC] round {:3d}: delivered {}/{}   mean latency {:.2f}s   energy {:.2f}J".format(
            round, int(np.sum(ok)), len(idx), m['mec_latency'][-1], m['mec_energy'][-1]))
        return selected

    def drop_stragglers(self):
        self.selected_users = [u for u in self.selected_users if u in self._on_time]
        return len(self.selected_users) > 0

    # ------------------------------------------------------------------ model exchange
    def send_parameters(self):
        """Global model -> every client, INCLUDING the BatchNorm running statistics (buffers)."""
        for user in self.users:
            user.set_parameters(self.model)

    def aggregate_parameters(self):
        """Weighted average of the on-time clients: parameters and floating-point buffers (BatchNorm statistics)."""
        if not self.drop_stragglers():
            print("no client finished on time - the global model is unchanged in this round")
            return
        total = float(sum(u.train_samples for u in self.selected_users))
        new_p = [torch.zeros_like(p.data) for p in self.model.parameters()]
        new_b = [torch.zeros_like(b.data, dtype=torch.float32) for b in self.model.buffers()]
        for u in self.selected_users:
            w = u.train_samples / total
            for acc, p in zip(new_p, u.model.parameters()):
                acc += w * p.data
            for acc, b in zip(new_b, u.model.buffers()):
                acc += w * b.data.float()
        for p, acc in zip(self.model.parameters(), new_p):
            p.data = acc
        for b, acc in zip(self.model.buffers(), new_b):
            b.data = acc.to(b.dtype)

    # ------------------------------------------------------------------ evaluation / logging
    def evaluate(self, save=True):
        """Accuracy and loss of the GLOBAL model on the test data of all clients."""
        correct, loss, samples, per_class = 0.0, 0.0, 0, 0
        for c in self.users:
            ct, c_loss, ns = c.test()
            correct, loss, samples = correct + ct, loss + float(c_loss) * ns, samples + ns
            per_class = per_class + c.last_per_class
        glob_acc, glob_loss = correct / samples, loss / samples
        seen = per_class[:, 1] > 0                                   # balanced accuracy = mean recall per class
        glob_bacc = float((per_class[seen, 0] / per_class[seen, 1]).mean())
        if save:
            self.metrics['glob_acc'].append(glob_acc)
            self.metrics['glob_bacc'].append(glob_bacc)
            self.metrics['glob_loss'].append(glob_loss)
        print("Global accuracy = {:.4f}, balanced accuracy = {:.4f}, loss = {:.3f}".format(glob_acc, glob_bacc, glob_loss))
        return glob_acc

    def save_results(self, args):
        alg = get_log_path(args, args.algorithm, self.seed)
        with h5py.File(os.path.join(self.save_path, alg + ".h5"), 'w') as hf:
            for key, val in self.metrics.items():
                hf.create_dataset(key, data=np.asarray(val, dtype=float))

    def train(self, args):
        for glob_iter in range(self.num_glob_iters):
            print("\n------------- Round", glob_iter, "-------------")
            self.send_parameters()
            self.evaluate()
            self.selected_users = self.select_users(glob_iter, self.num_users)
            self.local_round(glob_iter)
        self.send_parameters()
        self.evaluate()
        self.save_results(args)

    def local_round(self, glob_iter):
        """Local training of the selected clients followed by aggregation."""
        for user in self.selected_users:
            user.train(glob_iter)
        self.aggregate_parameters()
