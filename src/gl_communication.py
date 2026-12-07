import numpy as onp
from collections import defaultdict
from src.tn_classification import *

class GLNode:
    """
    One gossip-learning node (real user or synthetic user)
    """

    def __init__(self, user_id, df_user, alpha, tau, train_args):
        d, b, p, S, mean, std, time_window_size = train_args["mpo_ini"]
        init_model = {
            label: rand_anomdet_MPO(4*time_window_size, d, b, p, S, mean, std)
            for label in df_user["label"].unique()
        }
        self.user_id = user_id
        self.df = df_user
        self.model = init_model
        self.tau = tau
        self.alpha = alpha
        self.model_age = 0
        self.train_args = train_args

        # trajectory segments pointer
        self.df = self.df.sort_values(['DateTime'])
        self.traj_groups = list(self.df.groupby("trajectory_id"))
        self.traj_ptr = 0

    # Similarity + core selection
    @staticmethod
    def cosine_similarity(Wu, Wv):
        num = onp.sum(Wu * Wv)
        den = onp.linalg.norm(Wu) * onp.linalg.norm(Wv) + 1e-12
        return num / den

    def select_correlated_cores(self, peer):
        """
        Returns a dictionary of indices for each label where local and peer MPO cores are highly correlated.
        """
        K_uv = {}
        for label in self.model.keys():
            if label not in peer.model:
                continue
            K_uv[label] = []
            for i, (core_u, core_v) in enumerate(zip(self.model[label], peer.model[label])):
                sim = self.cosine_similarity(np.array(core_u.flatten()), np.array(core_v.flatten()))
                if sim > self.tau:
                    K_uv[label].append(i)
        
        return K_uv

    # MergeCores (in Algorithm GLTN)
    def merge_cores(self, peer):
        """
        Updates specific cores by averaging them with a peer's cores based on model age and correlation.
        """
        t_u, t_v = self.model_age, peer.model_age

        if t_u + t_v == 0:
            a = 0.5
        else:
            a = self.alpha * t_v / (t_u + t_v)

        K_dict = self.select_correlated_cores(peer)

        for label, indices in K_dict.items():
            for i in indices:
                self.model[label][i] = (1 - a) * self.model[label][i] + a * peer.model[label][i]

        self.model_age = max(t_u, t_v)

    # UpdateModel (in Algorithm GLTN)
    def update_model(self, df_traj, feature_map=None, verbose=False):
        """
        Local TN update on one trajectory segment
        """
        num_points = len(df_traj)
    
        for label in self.model.keys():
            if label not in df_traj["label"].values:
                continue
            MPO, *_ = train_label(
                label=label,
                df_train_full=df_traj,
                train_args = self.train_args,
                MPO_models=self.model,
                feature_map=feature_map if feature_map else None,
                verbose=verbose
            )
            self.model[label] = MPO

        self.model_age += num_points

    # One communication + update round
    def step(self, peer, feature_map=None):
        """
        One gossip round = one trajectory segment
        """
        if self.traj_ptr >= len(self.traj_groups):
            return False

        traj_id, df_traj = self.traj_groups[self.traj_ptr]

        # Gossip merge then update
        self.merge_cores(peer)
        self.update_model(df_traj, feature_map)

        self.traj_ptr += 1
        return True

def get_base_uid(node_id):
    return str(node_id).split("_syn")[0]

def generate_GLNode(df, train_args, alpha=0.5, tau=0.5):
    nodes = {}
    for uid, g in df.groupby("sub_user_id"):
        uid = str(uid)
        nodes[uid] = GLNode(uid, g, alpha, tau, train_args)
    return nodes

def run_gossip_simulation(df_real, df_syn, train_args, feature_map=None, alpha=0.5, tau=0.5):
    """
    Execute P2P Gossip Learning simulation.
    """
    nodes = {}
    
    for uid, g in df_real.groupby("sub_user_id"):
        uid = str(uid)
        nodes[uid] = GLNode(uid, g, alpha, tau, train_args)

    for (uid, syn_idx), g in df_syn.groupby(["sub_user_id", "syn"]):
        unique_syn_id = f"{uid}_syn{syn_idx}"
        nodes[unique_syn_id] = GLNode(unique_syn_id, g, alpha, tau, train_args)

    ordered_uids = [] # 1, 1_syn1, 1_syn2, 2, 2_syn1, 2_syn2 ...
    real_uids = sorted(df_real["sub_user_id"].unique())
    for uid in real_uids:
        ordered_uids.append(str(uid))
        syn_ids = [k for k in nodes.keys()
            if k != uid and get_base_uid(k) == get_base_uid(uid) and "_syn" in k]
        ordered_uids.extend(sorted(syn_ids))

    # PHASE 1: Gossip Learning
    active = True
    all_node_keys = list(nodes.keys())
    rng = onp.random.default_rng(seed=42)
    round = 1
    while active:
        active = False
        print("\n" + "-"*10, f"Communication age {round}", "-"*10)
        for uid in ordered_uids:
            node = nodes[uid]
            is_real = "syn" not in uid
            peers = [k for k in all_node_keys
                if k != uid and get_base_uid(k) == get_base_uid(uid)]
            if not peers:
                continue
            peer_id = rng.choice(peers)
            peer_node = nodes[peer_id]
            u_type = "REAL" if is_real else "SYN "
            p_type = "REAL" if "syn" not in peer_id else "SYN "
            print(f"\n[{u_type} {uid}] <-- [{p_type} {peer_id}]")
            res = node.step(peer_node, feature_map)
            active = active or res
        round = round + 1

    # PHASE 2: Local Fine-tuning
    print("\n" + "-"*10, f"Local fine-tuning", "-"*10)
    for uid in ordered_uids:
        if "syn" in uid:
            continue  # only train the real users
        node = nodes[uid]
        print(f"\n[REAL {uid}]")
        node.update_model(node.df, feature_map, verbose=True)

    return nodes

def gossip_evaluation(nodes, train_args, feature_map, purpose, df_real=None, df_syn=None, alpha=0.5, tau=0.5):
    """
    Evaluate gossip learning models.

    Returns
    -------
    - all_acc : (list) Overall accuracy per node
    - all_label_acc : (dict) Mean accuracy per label
    - all_label_scores : (dict) Mean score per label
    - y_pred_all : (np.ndarray) Concatenated predictions
    """
    if df_real is None:
        df_real = []
    if df_syn is None:
        df_syn = []

    eval_nodes = {}

    if len(df_real) == 0 or len(df_syn) == 0:
        eval_nodes = nodes

    else:
        for uid, g in df_real.groupby("sub_user_id"):
            uid = str(uid)
            node = GLNode(uid, g, alpha, tau, train_args)
            node.model = nodes[uid].model
            eval_nodes[uid] = node

        for (uid, syn_idx), g in df_syn.groupby(["sub_user_id", "syn"]):
            unique_syn_id = f"{uid}_syn{syn_idx}"
            node = GLNode(unique_syn_id, g, alpha, tau, train_args)
            node.model = nodes[unique_syn_id].model
            eval_nodes[unique_syn_id] = node

    # Evaluation
    all_acc = []
    label_acc_collect = defaultdict(list)
    label_scores_dict = defaultdict(list)
    y_pred_dict = {"REAL": [], "SYN": []}

    print("\n" + "-"*10, f"Evaluation: {purpose}", "-"*10)

    for node_id, node in eval_nodes.items():
        if "syn" in node_id:
            continue  # only evaluate the real users
        u_type = "REAL" if "syn" not in node_id else "SYN"
        print(f"\n[{u_type} {node_id}]")

        node.df = node.df.sort_values("orig_idx").reset_index(drop=True)
        acc, label_acc, label_scores, y_pred = evaluate(node.df, node.model, feature_map, purpose)
        labels = list(node.model.keys())+list(node.df["label"].unique())

        all_acc.append(acc)
        for label in labels:
            label_acc_collect[label].append(label_acc.get(label, np.nan))
        label_scores = {label: label_scores[i] for i, label in enumerate(labels)}
        y_pred_dict[u_type].extend(y_pred)

    acc_mean = float(onp.mean(all_acc))
    label_acc_dict = {label: float(onp.mean(vals)) for label, vals in label_acc_collect.items()}
    for label, scores in label_scores.items():
        label_scores_dict[label].append(scores)
    y_pred_dict["REAL"] = onp.array(y_pred_dict["REAL"])
    y_pred_dict["SYN"]  = onp.array(y_pred_dict["SYN"])

    return acc_mean, label_acc_dict, label_scores_dict, y_pred_dict