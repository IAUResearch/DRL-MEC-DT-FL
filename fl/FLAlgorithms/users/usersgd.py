import torch

from FLAlgorithms.users.userbase import User


class UserSGD(User):
    def __init__(self, args, id, model, train_data, test_data):
        super().__init__(args, id, model, train_data, test_data)

    def compute_gradients(self):
        """Mean gradient of the global model over K mini-batches (K = 1 is plain FedSGD).
        Returns COPIES of the gradients (the earlier version returned references and accumulated them twice)."""
        self.model.train()
        acc = [torch.zeros_like(p.data) for p in self.model.parameters()]
        for _ in range(self.K):
            result = self.get_next_train_batch()
            self.model.zero_grad()
            loss = self.loss(self.model(result['X'])['output'], result['y'])
            loss.backward()
            for a, p in zip(acc, self.model.parameters()):
                if p.grad is not None:
                    a += p.grad.detach()
        return [a / self.K for a in acc]
