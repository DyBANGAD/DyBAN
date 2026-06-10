from torch import nn
import torch
import torch.nn.functional as F


def cosine_similarity(z1, z2):
    assert z1.size() == z2.size()
    z1 = F.normalize(z1, p=2, dim=1)
    z2 = F.normalize(z2, p=2, dim=1)
    return torch.mm(z1, z2.t())


def contrastive_loss(a, b, tau=0.02, reduction="mean"):
    similarity = cosine_similarity(a, b) / tau
    labels = torch.arange(
        similarity.size(0), dtype=torch.long, device=similarity.device
    )
    return F.cross_entropy(similarity, labels, reduction=reduction)


def _pairwise_similarity(a, b):
    a = F.normalize(a, p=2, dim=1)
    b = F.normalize(b, p=2, dim=1)
    return torch.mm(a, b.t())


def _sample_global_negative_ids(history, exclude_ids, num_neg, device):
    all_ids = torch.arange(history.num_nodes, device=device)
    if exclude_ids.numel() > 0:
        mask = torch.ones(history.num_nodes, dtype=torch.bool, device=device)
        mask[torch.unique(exclude_ids)] = False
        candidates = all_ids[mask]
    else:
        candidates = all_ids

    if candidates.numel() == 0 or num_neg <= 0:
        return torch.empty(0, dtype=torch.long, device=device)

    sample_size = min(num_neg, candidates.numel())
    perm = torch.randperm(candidates.numel(), device=device)[:sample_size]
    return candidates[perm]


class DyBANLoss:

    def __init__(
        self,
        tau: float = 0.02,
        alpha: float = 1.0,
        gamma: float = 1.0,
        negative_sampling: str = "global_random",
        num_negative_samples: int = 64,
    ):
        self.tau = tau
        self.alpha = alpha
        self.gamma = gamma
        self.negative_sampling = negative_sampling
        self.num_negative_samples = num_negative_samples

    def _negative_terms(
        self,
        stru_enc,
        cur_mem,
        prev_mem,
        history,
        current_node_ids,
        device,
    ):
        if self.negative_sampling == "global_random":
            neg_mem = history.get_history(
                torch.randint(
                    0, history.num_nodes, size=(cur_mem.size(0),), device=device
                )
            )
            his_neg = torch.exp(_pairwise_similarity(cur_mem, neg_mem)).sum(dim=1).log()
            stru_neg = (
                torch.exp(_pairwise_similarity(stru_enc, neg_mem)).sum(dim=1).log()
            )
            return his_neg, stru_neg

        global_neg_ids = _sample_global_negative_ids(
            history, current_node_ids, self.num_negative_samples, device
        )
        global_neg_mem = (
            history.get_history(global_neg_ids) if global_neg_ids.numel() > 0 else None
        )

        batch_his_sim = _pairwise_similarity(cur_mem, prev_mem)
        batch_stru_sim = _pairwise_similarity(stru_enc, prev_mem)
        eye_mask = torch.eye(cur_mem.size(0), dtype=torch.bool, device=device)
        batch_his_sim = batch_his_sim.masked_fill(eye_mask, float("-inf"))
        batch_stru_sim = batch_stru_sim.masked_fill(eye_mask, float("-inf"))

        if global_neg_mem is not None:
            global_his_sim = _pairwise_similarity(cur_mem, global_neg_mem)
            global_stru_sim = _pairwise_similarity(stru_enc, global_neg_mem)
            his_scores = torch.cat([batch_his_sim, global_his_sim], dim=1)
            stru_scores = torch.cat([batch_stru_sim, global_stru_sim], dim=1)
        else:
            his_scores = batch_his_sim
            stru_scores = batch_stru_sim

        his_neg = torch.logsumexp(his_scores, dim=1)
        stru_neg = torch.logsumexp(stru_scores, dim=1)
        return his_neg, stru_neg

    def __call__(
        self, stru_enc, cur_mem, prev_mem, beh_repr, history, current_node_ids, device
    ):
        his_pos = contrastive_loss(prev_mem, cur_mem, self.tau, reduction="none")
        stru_pos = contrastive_loss(stru_enc, cur_mem, self.tau, reduction="none")

        his_neg, stru_neg = self._negative_terms(
            stru_enc, cur_mem, prev_mem, history, current_node_ids, device
        )

        beh_pos = contrastive_loss(stru_enc, beh_repr, self.tau, reduction="none")

        global_neg_ids = _sample_global_negative_ids(
            history, current_node_ids, self.num_negative_samples, device
        )
        if global_neg_ids.numel() > 0:
            global_neg_mem = history.get_history(global_neg_ids)
            beh_neg_sim = _pairwise_similarity(stru_enc, global_neg_mem)
            beh_neg = torch.logsumexp(beh_neg_sim, dim=1)
        else:
            beh_neg = torch.zeros_like(beh_pos)

        loss = (
            (his_pos + his_neg)
            + self.alpha * (stru_pos + stru_neg)
            + self.gamma * (beh_pos + beh_neg)
        ).mean()
        return loss


class DyBANScore:

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        mode: str = "raw",
        eps: float = 1e-6,
    ):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.mode = mode
        self.eps = eps

    def compute_components(self, stru_enc, cur_mem, prev_mem, beh_repr):
        d_stru = 1 - torch.diag(cosine_similarity(stru_enc, cur_mem)).view(-1)
        d_his = 1 - torch.diag(cosine_similarity(cur_mem, prev_mem)).view(-1)
        d_beh = 1 - torch.diag(cosine_similarity(stru_enc, beh_repr)).view(-1)
        return d_stru, d_his, d_beh

    @staticmethod
    def compute_stats(score_sums, eps=1e-6):
        count = max(score_sums["count"], 1)
        stru_mean = score_sums["stru_sum"] / count
        his_mean = score_sums["his_sum"] / count
        beh_mean = score_sums.get("beh_sum", 0.0) / count
        stru_var = max(score_sums["stru_sq_sum"] / count - stru_mean * stru_mean, 0.0)
        his_var = max(score_sums["his_sq_sum"] / count - his_mean * his_mean, 0.0)
        beh_var = max(
            score_sums.get("beh_sq_sum", 0.0) / count - beh_mean * beh_mean, 0.0
        )
        stats = {
            "stru_mean": stru_mean,
            "stru_std": max(stru_var**0.5, eps),
            "his_mean": his_mean,
            "his_std": max(his_var**0.5, eps),
            "beh_mean": beh_mean,
            "beh_std": max(beh_var**0.5, eps),
            "stru_var": stru_var,
            "his_var": his_var,
            "beh_var": beh_var,
        }
        if score_sums.get("stru_values") is not None and score_sums["stru_values"]:
            stru_values = torch.cat(score_sums["stru_values"])
            his_values = torch.cat(score_sums["his_values"])
            beh_values = torch.cat(score_sums["beh_values"])
            stats.update(
                {
                    "stru_median": stru_values.median().item(),
                    "stru_mad": max(
                        (stru_values - stats["stru_median"]).abs().median().item(), eps
                    ),
                    "his_median": his_values.median().item(),
                    "his_mad": max(
                        (his_values - stats["his_median"]).abs().median().item(), eps
                    ),
                    "beh_median": beh_values.median().item(),
                    "beh_mad": max(
                        (beh_values - stats["beh_median"]).abs().median().item(), eps
                    ),
                }
            )
        return stats

    def __call__(self, d_stru, d_his, d_beh, stats=None):
        if self.mode == "raw" or stats is None:
            return self.alpha * d_stru + self.beta * d_his + self.gamma * d_beh

        stru_mean = d_stru.new_tensor(stats["stru_mean"])
        stru_std = d_stru.new_tensor(stats["stru_std"])
        his_mean = d_his.new_tensor(stats["his_mean"])
        his_std = d_his.new_tensor(stats["his_std"])
        beh_mean = d_beh.new_tensor(stats["beh_mean"])
        beh_std = d_beh.new_tensor(stats["beh_std"])

        z_stru = (d_stru - stru_mean) / stru_std
        z_his = (d_his - his_mean) / his_std
        z_beh = (d_beh - beh_mean) / beh_std

        if self.mode == "zsum":
            return self.alpha * z_stru + self.beta * z_his + self.gamma * z_beh
        if self.mode == "zmax":
            return torch.maximum(
                torch.maximum(self.alpha * z_stru, self.beta * z_his),
                self.gamma * z_beh,
            )
        if self.mode == "varw":
            w_stru = 1.0 / (stats["stru_var"] + self.eps)
            w_his = 1.0 / (stats["his_var"] + self.eps)
            w_beh = 1.0 / (stats["beh_var"] + self.eps)
            w_sum = w_stru + w_his + w_beh
            return (w_stru * d_stru + w_his * d_his + w_beh * d_beh) / w_sum
        if self.mode == "madsum":
            stru_median = d_stru.new_tensor(stats["stru_median"])
            stru_mad = d_stru.new_tensor(stats["stru_mad"])
            his_median = d_his.new_tensor(stats["his_median"])
            his_mad = d_his.new_tensor(stats["his_mad"])
            beh_median = d_beh.new_tensor(stats["beh_median"])
            beh_mad = d_beh.new_tensor(stats["beh_mad"])
            return (
                self.alpha * (d_stru - stru_median) / stru_mad
                + self.beta * (d_his - his_median) / his_mad
                + self.gamma * (d_beh - beh_median) / beh_mad
            )
        raise ValueError(f"Unsupported score mode: {self.mode}")


class BehaviorProjectionHead(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, behavior_repr: torch.Tensor) -> torch.Tensor:
        return self.net(behavior_repr)
