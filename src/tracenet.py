"""TraceNet and its code-supervised objectives, independent of the evaluation reference."""

import torch
from torch import nn
from torch.nn import functional as F


N_LEADS, N_CLASSES, FEATURES = 12, 5, 64


class LeadStem(nn.Sequential):
    def __init__(self):
        layers = []
        in_width = 1
        for width, kernel, stride in ((8, 15, 4), (16, 9, 2), (24, 7, 2), (32, 7, 2), (64, 7, 1)):
            in_channels, channels = N_LEADS * in_width, N_LEADS * width
            layers.extend((
                nn.Conv1d(in_channels, channels, kernel, stride, kernel // 2, groups=N_LEADS, bias=False),
                nn.BatchNorm1d(channels),
                nn.GELU(),
            ))
            in_width = width
        super().__init__(*layers)

    def forward(self, x):
        return super().forward(x).reshape(len(x), N_LEADS, FEATURES, 32)


class ResidualEmbedding(nn.Module):
    def __init__(self, input_dim, width=384):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU())
        self.residual = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128))

    def forward(self, features):
        h = self.input(features)
        return F.normalize(self.output(h + self.residual(h)), dim=-1, eps=1e-8)


class TraceNet(nn.Module):
    def __init__(self, global_dim, n_subclasses):
        super().__init__()
        self.stem = LeadStem()
        self.lead_position = nn.Parameter(torch.empty(1, 1, N_LEADS, FEATURES))
        self.class_position = nn.Parameter(torch.empty(1, N_CLASSES, 1, FEATURES))
        nn.init.normal_(self.lead_position, std=0.02)
        nn.init.normal_(self.class_position, std=0.02)
        self.interaction = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d_model=FEATURES, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True,
        ), num_layers=2, enable_nested_tensor=False)
        self.lead_head = nn.Linear(FEATURES, 1)
        self.subclass_head = nn.Linear(N_CLASSES * FEATURES, n_subclasses)
        self.global_projection = nn.Linear(global_dim, 128)
        self.prob_projection = nn.Linear(N_CLASSES, 16)
        self.retrieval = ResidualEmbedding(N_LEADS * FEATURES + N_CLASSES * N_LEADS + 128 + 16, width=768)

    def forward(self, signals, frozen, *, auxiliary=False, retrieval=True):
        temporal = frozen["class_temporal_map"]
        total = temporal.sum(dim=-1, keepdim=True)
        weights = torch.where(total > 0, temporal / total.clamp_min(1e-8), 1 / temporal.shape[-1])
        leads = self.stem(signals).flatten(1, 2)
        gated = (weights @ leads.transpose(1, 2)).reshape(len(signals), N_CLASSES, N_LEADS, FEATURES)
        h = gated + self.lead_position + self.class_position
        h = self.interaction(h.reshape(-1, N_LEADS, FEATURES)).reshape_as(h)
        logits = self.lead_head(h).squeeze(-1)
        dist = logits.softmax(dim=-1)
        output = {"lead_logits": logits, "lead_dist": dist}
        if auxiliary:
            pooled = (dist.unsqueeze(-1) * h).sum(dim=-2)
            output["subclass_logits"] = self.subclass_head(pooled.flatten(1))
        if retrieval:
            probs = frozen["probs"]
            weighted = (h * probs[:, :, None, None]).sum(dim=1)
            output["z"] = self.retrieval(torch.cat((
                weighted.flatten(1), dist.flatten(1), self.global_projection(frozen["global_feat"]),
                self.prob_projection(probs),
            ), dim=1))
        return output


class MetricMLP(nn.Module):
    def __init__(self, global_dim):
        super().__init__()
        self.retrieval = ResidualEmbedding(global_dim + N_CLASSES)

    def forward(self, signals, frozen):
        return {"z": self.retrieval(torch.cat((frozen["global_feat"], frozen["probs"]), dim=1))}


def causal_loss(output, drops, active):
    sums = drops.sum(dim=-1, keepdim=True)
    target = drops / torch.where(sums > 0, sums, 1)
    mask = active & (sums.squeeze(-1) > 0)
    kl = F.kl_div(output["lead_logits"].log_softmax(dim=-1), target, reduction="none").sum(-1)
    smooth = F.smooth_l1_loss(output["lead_dist"], target, reduction="none").mean(-1)
    return ((kl + smooth) * mask).sum() / mask.sum().clamp_min(1)


def contrastive_pairs(codes, labels, code_parents):
    shared_code = codes @ codes.T > 0
    pure_norm = (labels[:, 0] > 0) & (labels[:, 1:].sum(dim=1) == 0)
    off_diagonal = ~torch.eye(len(codes), dtype=torch.bool, device=codes.device)
    positive = (shared_code | (pure_norm[:, None] & pure_norm)) & off_diagonal

    known = (codes @ code_parents > 0) & (labels[:, 1:] > 0)
    same_known_class = known.float() @ known.float().T > 0
    same_class = labels[:, 1:] @ labels[:, 1:].T > 0
    hard = same_known_class & ~positive & off_diagonal
    ambiguous = same_class & ~same_known_class & ~positive & off_diagonal
    return positive, hard, ambiguous, off_diagonal


def supervised_contrastive(z, codes, labels, code_parents, hard_weight, temperature=0.07):
    positive, hard, ambiguous, off_diagonal = contrastive_pairs(codes, labels, code_parents)
    similarity = (z @ z.T) / temperature
    # Weights multiply each negative's contribution in the denominator.
    weights = torch.where(hard, hard_weight, torch.where(ambiguous, 0.5, 1.0))
    denominator = (similarity + weights.log()).masked_fill(~off_diagonal, -1e9).logsumexp(dim=1)
    n_positive = positive.sum(dim=1)
    mean_positive = (similarity * positive).sum(dim=1) / n_positive.clamp_min(1)
    valid = n_positive > 0
    loss = torch.where(valid, denominator - mean_positive, 0)
    return loss.sum() / valid.sum().clamp_min(1)
