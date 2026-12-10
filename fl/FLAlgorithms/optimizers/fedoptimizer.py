from torch.optim import Optimizer


class SGDOptimizer(Optimizer):
    """Plain mini-batch SGD:  w <- w - lr * grad"""

    def __init__(self, params, lr=0.01):
        super().__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    p.data = p.data - group['lr'] * p.grad.data


class FedProxOptimizer(Optimizer):
    """SGD on  F_d(w) + (lamda / 2) * ||w - w_global||^2 :   w <- w - lr * (grad + lamda * (w - w_global))
    (no additional weight decay, so that FedProx differs from FedAvg ONLY by the proximal term)."""

    def __init__(self, params, lr=0.01, lamda=0.1):
        super().__init__(params, dict(lr=lr, lamda=lamda))

    def step(self, global_params):
        for group in self.param_groups:
            for p, pstar in zip(group['params'], global_params):
                if p.grad is not None:
                    p.data = p.data - group['lr'] * (p.grad.data + group['lamda'] * (p.data - pstar.data))
