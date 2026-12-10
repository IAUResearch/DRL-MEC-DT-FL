from FLAlgorithms.users.userbase import User


class UserAVG(User):
    def __init__(self, args, id, model, train_data, test_data):
        super().__init__(args, id, model, train_data, test_data)

    def train(self, glob_iter):
        """local_epochs x K mini-batch SGD steps starting from the global model."""
        self.model.train()
        for _ in range(self.local_epochs):
            for _ in range(self.K):
                result = self.get_next_train_batch()
                self.optimizer.zero_grad()
                loss = self.loss(self.model(result['X'])['output'], result['y'])
                loss.backward()
                self.optimizer.step()
        self.set_lr(glob_iter)
