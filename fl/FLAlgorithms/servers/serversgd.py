import torch

from FLAlgorithms.users.usersgd import UserSGD
from FLAlgorithms.servers.serverbase import Server


class FedSGD(Server):
    """Every selected client sends ONE gradient of the global model per round; the server takes one step."""

    def __init__(self, args, model, seed):
        super().__init__(args, model, seed)
        self.add_users(args, model, UserSGD)
        print("FedSGD: clients per round / total:", args.num_users, "/", len(self.users))
        self.init_mec(args)

    def local_round(self, glob_iter):
        grads = {u: u.compute_gradients() for u in self.selected_users}
        if not self.drop_stragglers():
            print("no client finished on time - the global model is unchanged in this round")
            return
        total = float(sum(u.train_samples for u in self.selected_users))
        with torch.no_grad():
            for i, p in enumerate(self.model.parameters()):
                g = sum(grads[u][i] * (u.train_samples / total) for u in self.selected_users)
                p.data -= self.learning_rate * g
