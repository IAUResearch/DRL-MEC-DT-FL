from FLAlgorithms.users.userbase import User
from FLAlgorithms.optimizers.fedoptimizer import FedProxOptimizer


class UserFedProx(User):
    def __init__(self, args, id, model, train_data, test_data):
        super().__init__(args, id, model, train_data, test_data)
        self.optimizer = FedProxOptimizer(self.model.parameters(), lr=self.learning_rate, lamda=self.lamda)

    def train(self, glob_iter):
        """Same as FedAvg, plus the proximal term towards the global model received at the start of the round
        (self.local_model holds a copy of it, see User.set_parameters)."""
        self.model.train()
        for _ in range(self.local_epochs):
            for _ in range(self.K):
                result = self.get_next_train_batch()
                self.optimizer.zero_grad()
                loss = self.loss(self.model(result['X'])['output'], result['y'])
                loss.backward()
                self.optimizer.step(self.local_model)
        self.set_lr(glob_iter)
