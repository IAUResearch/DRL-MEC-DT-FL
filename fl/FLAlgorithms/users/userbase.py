import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from FLAlgorithms.optimizers.fedoptimizer import SGDOptimizer


class User:
    """Base class of a federated-learning client."""

    def __init__(self, args, id, model, train_data, test_data):
        self.device = torch.device(args.device)
        self.model = copy.deepcopy(model[0]).to(self.device)
        self.id = id
        self.train_samples = len(train_data)
        self.test_samples = len(test_data)
        self.batch_size = args.batch_size
        self.learning_rate = args.learning_rate
        self.lr_decay = args.lr_decay
        self.lamda = args.lamda
        self.local_epochs = args.local_epochs
        self.K = args.K
        self.trainloader = DataLoader(train_data, self.batch_size, shuffle=True, drop_last=len(train_data) > self.batch_size)
        self.testloaderfull = DataLoader(test_data, args.test_batch)   # evaluated in batches (fits on a GPU)
        self.iter_trainloader = iter(self.trainloader)
        self.local_model = copy.deepcopy(list(self.model.parameters()))     # copy of the last global model
        self.n_classes = getattr(model[0], "output_dim", None)
        if getattr(args, "balanced_loss", False):
            # class-balanced loss from the client's OWN label counts (no data leaves the client)
            labels = torch.as_tensor([int(y) for _, y in train_data])
            counts = torch.bincount(labels, minlength=self.n_classes).float()
            w = torch.where(counts > 0, counts.sum() / (len(counts) * counts.clamp(min=1)), torch.zeros_like(counts))
            self.loss = nn.NLLLoss(weight=w.to(self.device))
        else:
            self.loss = nn.NLLLoss()
        self.optimizer = SGDOptimizer(self.model.parameters(), lr=self.learning_rate)

    def set_lr(self, glob_iter):
        """Exponential learning-rate decay per communication round (same for every algorithm)."""
        for group in self.optimizer.param_groups:
            group['lr'] = self.learning_rate * (self.lr_decay ** (glob_iter + 1))

    def set_parameters(self, model):
        """Receive the global model: parameters AND buffers (BatchNorm running mean / variance)."""
        for old, new, local in zip(self.model.parameters(), model.parameters(), self.local_model):
            old.data = new.data.clone()
            local.data = new.data.clone()
        for old, new in zip(self.model.buffers(), model.buffers()):
            old.data = new.data.clone()

    def test(self):
        self.model.eval()
        correct, loss = 0, 0.0
        per_class = torch.zeros(self.n_classes, 2)                 # [correct, total] per class
        with torch.no_grad():
            for x, y in self.testloaderfull:
                x, y = x.to(self.device), y.to(self.device)
                output = self.model(x)['output']
                loss += float(nn.functional.nll_loss(output, y, reduction='sum'))
                hit = torch.argmax(output, dim=1) == y
                correct += int(torch.sum(hit))
                per_class[:, 0] += torch.bincount(y[hit], minlength=self.n_classes).float().cpu()
                per_class[:, 1] += torch.bincount(y, minlength=self.n_classes).float().cpu()
        self.last_per_class = per_class
        return correct, loss / max(self.test_samples, 1), self.test_samples

    def get_next_train_batch(self):
        try:
            X, y = next(self.iter_trainloader)
        except StopIteration:
            self.iter_trainloader = iter(self.trainloader)
            X, y = next(self.iter_trainloader)
        return {'X': X.to(self.device), 'y': y.to(self.device)}
