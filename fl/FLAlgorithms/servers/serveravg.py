from FLAlgorithms.users.useravg import UserAVG
from FLAlgorithms.servers.serverbase import Server


class FedAvg(Server):
    def __init__(self, args, model, seed):
        super().__init__(args, model, seed)
        self.add_users(args, model, UserAVG)
        print("FedAvg: clients per round / total:", args.num_users, "/", len(self.users))
        self.init_mec(args)
