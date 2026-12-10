from FLAlgorithms.users.userFedProx import UserFedProx
from FLAlgorithms.servers.serverbase import Server


class FedProx(Server):
    """FedAvg aggregation; the clients minimise  F_d(w) + (lamda / 2) * ||w - w_global||^2."""

    def __init__(self, args, model, seed):
        super().__init__(args, model, seed)
        self.add_users(args, model, UserFedProx)
        print("FedProx (lamda = {}): clients per round / total: {} / {}".format(args.lamda, args.num_users, len(self.users)))
        self.init_mec(args)
