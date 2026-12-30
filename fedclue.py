"""FedCLUE on frozen image and text embeddings. Modality 0 is image, 1 is text."""

import argparse
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# Paper defaults. Client IDs are zero-based.
N_TRAIN, N_QUERY = 5000, 2000
N_CLIENTS, DIRICHLET_ALPHA = 10, 0.3
IMAGE_ONLY, TEXT_ONLY, COARSE_ONLY = (4, 8), (3, 9), (1, 4, 7)

HIER_STEPS, HIER_LR, PRIOR = 120, 8e-4, 5
RADIAL_GAP, R_MIN, R_MAX = 0.12, 0.25, 1.8
SIBLING_GAP, SIBLING_WEIGHT, RECON_WEIGHT = 0.2, 0.5, 20
NAME_TEMP, PROTOTYPE_TEMP = 0.07, 0.16

MINE_K, NEG_K, TRIPLETS_PER_QUERY = 80, 64, 3
EDITOR_ROUNDS, EDITOR_LR, BATCH_SIZE = 12, 7e-4, 64
MARGIN, EDITOR_TEMP, DRIFT_WEIGHT = 0.08, 0.005, 3

CAL_ROUNDS, CAL_STEPS, CAL_LR = 88, 8, 0.15
CAL_HOLDOUT, CAL_TOP_K, CAL_TEMP = 0.20, 100, 0.03
ALPHA_INIT, ALPHA_MAX = 0.05, 3.2
FIT_WIDTH = 0.01   # Select close training pairs to fit alpha.
BAND_WIDTH = 0.08  # Restrict rank swaps at inference.
MULTIPLIER, TOP_K = 4.0, 200


def partition(labels, rng):
    """Partition training rows by their least frequent positive label."""
    primary = np.where(labels, labels.sum(0), np.inf).argmin(1)
    clients = [[] for _ in range(N_CLIENTS)]
    for label in np.unique(primary):
        ids = rng.permutation(np.flatnonzero(primary == label))
        sizes = rng.multinomial(len(ids), rng.dirichlet(np.full(N_CLIENTS, DIRICHLET_ALPHA)))
        for client, block in zip(clients, np.split(ids, sizes.cumsum()[:-1])):
            client.extend(block.tolist())
    return [np.asarray(ids, dtype=np.int64) for ids in clients]


def modalities(client):
    if client in IMAGE_ONLY:
        return (0,)
    if client in TEXT_ONLY:
        return (1,)
    return (0, 1)


def coarse_only(client):
    return client in COARSE_ONLY


# Hierarchy construction and prototype aggregation

def lorentz(x):
    r = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.cat((r.cosh(), r.sinh() * x / r), dim=-1)


def distance(x, y):
    x, y = lorentz(x), lorentz(y)
    inner = x[:, :1] @ y[:, :1].T - x[:, 1:] @ y[:, 1:].T
    return inner.clamp_min(1.000001).acosh()


def fit_hierarchy(names, parent):
    """Fit Lorentz anchors to the public class names and parent edges."""
    d = names.shape[1]
    project = nn.Linear(d, d, device=names.device)
    decode = nn.Linear(d, d, device=names.device)
    with torch.no_grad():
        identity = torch.eye(d, device=names.device)
        project.weight.copy_(identity * 0.6)
        decode.weight.copy_(identity / 0.6)
        project.bias.zero_()
        decode.bias.zero_()
    opt = torch.optim.AdamW([*project.parameters(), *decode.parameters()], lr=HIER_LR)
    u = len(parent) + parent
    v = torch.arange(len(parent), device=names.device)
    i, j = (parent[:, None] == parent).triu(1).nonzero(as_tuple=True)
    for _ in range(HIER_STEPS):
        a = project(names)
        r = a.norm(dim=1)
        x, y = lorentz(a[u]), lorentz(a[v])
        inner = (x[:, 0] * y[:, 0] - (x[:, 1:] * y[:, 1:]).sum(1)).clamp_min(1.000001)
        size = x[:, 1:].norm(dim=1)
        cosine = (y[:, 0] - x[:, 0] * inner) / (size.clamp_min(0.02) * (inner.square() - 1).sqrt())
        angle = cosine.clamp(-0.99999, 0.99999).acos()
        aperture = (0.2 / x[:, 1:].norm(dim=1).clamp_min(0.201)).asin()
        sibling = (SIBLING_GAP - distance(a, a)[i, j]).relu().mean() if len(i) else 0.0
        loss = ((angle - aperture).relu().mean() + (RADIAL_GAP + r[u] - r[v]).relu().mean()
                + (R_MIN - r[u]).relu().mean() + (r - R_MAX).relu().mean()
                + SIBLING_WEIGHT * sibling + RECON_WEIGHT * (decode(a) - names).square().mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    project.requires_grad_(False)
    return project, project(names)


@torch.no_grad()
def aggregate(project, anchors, train, fine, coarse, clients):
    """Each client contributes sums and counts for observable nodes and modalities."""
    sums = anchors.new_zeros(2, *anchors.shape)
    counts = anchors.new_zeros(2, len(anchors))
    for c, ids in enumerate(clients):
        observed = torch.cat((fine[ids], coarse[ids]), dim=1)
        if coarse_only(c):
            observed[:, :fine.shape[1]] = 0
        for m in modalities(c):
            sums[m] += observed.T @ project(train[m, ids])
            counts[m] += observed.sum(0)
    return (sums + PRIOR * anchors) / (counts[..., None] + PRIOR), counts / (counts + PRIOR)


# Federated query editing

class QueryEditor(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2 * d + 2, 256), nn.GELU())
        self.delta = nn.Linear(256, d)
        self.gate = nn.Linear(256, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, q, m):
        # The editor uses the frozen query and modality, with a zero auxiliary block.
        h = self.body(torch.cat((q, torch.zeros_like(q), F.one_hot(m, 2).float()), dim=1))
        return F.normalize(q + self.gate(h).sigmoid() * self.delta(h), dim=1)

    def edit(self, queries, m):
        direction = torch.full((len(queries),), m, dtype=torch.long, device=queries.device)
        return torch.cat([self(x, t) for x, t in zip(queries.split(128), direction.split(128))])


def local_candidates(train, m, q, ids, k):
    scores = train[m, q] @ train[1 - m, ids].T
    scores.masked_fill_(q[:, None] == ids, -torch.inf)
    return ids[scores.topk(min(k, len(ids) - 1), dim=1).indices]


def mine_triplets(train, fine, coarse, clients, rng, seed):
    """Sample local triplets with replacement in each retrieval direction."""
    jitter = np.random.default_rng([seed, 172198])
    triplets = {}
    for c, indices in enumerate(clients):
        if len(modalities(c)) < 2 or len(indices) < 3:
            continue
        labels = coarse if coarse_only(c) else fine
        ids = torch.as_tensor(indices, device=train.device)
        rows = []
        for m in (0, 1):
            for q in ids.split(128):
                pool = local_candidates(train, m, q, ids, MINE_K)
                hits = (labels[q, None] * labels[pool]).sum(2) > 0
                for idx, candidates, hit in zip(q.tolist(), pool.cpu().numpy(), hits.cpu().numpy()):
                    pos, neg = candidates[hit], candidates[~hit]
                    if not len(pos) or not len(neg):
                        continue
                    positives = rng.choice(pos, size=TRIPLETS_PER_QUERY)
                    # Two draws yield uniform ranks while preserving the paper's random stream.
                    bins = min(12, len(neg))
                    draws = rng.choice(bins, size=TRIPLETS_PER_QUERY)
                    quantiles = (draws + jitter.random(TRIPLETS_PER_QUERY)) / bins
                    negatives = neg[(quantiles * min(NEG_K, len(neg))).astype(int)]
                    rows.extend((m, idx, p, n) for p, n in zip(positives, negatives))
        if rows:
            triplets[c] = torch.as_tensor(rows, device=train.device, dtype=torch.long)
    if not triplets:
        raise ValueError("No paired client has both positives and negatives. Check labels and training size.")
    return triplets


def train_editor(train, triplets):
    editor = QueryEditor(train.shape[-1]).to(train.device)
    # Weight each client by its number of eligible (modality, query) pairs.
    total = sum(len(rows) // TRIPLETS_PER_QUERY for rows in triplets.values())
    for _ in range(EDITOR_ROUNDS):
        updates = {k: torch.zeros_like(v) for k, v in editor.state_dict().items()}
        for rows in triplets.values():
            local = deepcopy(editor)
            opt = torch.optim.AdamW(local.parameters(), lr=EDITOR_LR)
            order = torch.randperm(len(rows), device=train.device)
            for batch in rows[order].split(BATCH_SIZE):
                m, i, p, n = batch.T
                q = train[m, i]
                edited = local(q, m)
                diff = train[1 - m, n] - train[1 - m, p]
                ranking = F.softplus(((edited * diff).sum(1) + MARGIN) / EDITOR_TEMP).mean()
                drift = (edited - q).square().sum(1).mean()
                opt.zero_grad()
                (ranking + DRIFT_WEIGHT * drift).backward()
                opt.step()
            for key, value in local.state_dict().items():
                updates[key].add_(value, alpha=len(rows) // TRIPLETS_PER_QUERY)
        editor.load_state_dict({k: v / total for k, v in updates.items()})
    return editor.eval().requires_grad_(False)


# Hierarchical agreement and score-band reranking

def bands(scores, width):
    return ((scores.amax(1, keepdim=True) - scores) / width).floor().long()


def rerank(scores, agreement, alpha):
    """Sort by band, then corrected score, then original CLIP rank."""
    group = bands(scores, BAND_WIDTH)
    corrected = scores + MULTIPLIER * alpha * agreement
    order = corrected.argsort(dim=1, descending=True, stable=True)
    by_band = group.gather(1, order).argsort(dim=1, stable=True)
    return order.gather(1, by_band)


class FedCLUE(nn.Module):
    def __init__(self, project, editor, names, parent, anchors, bank, rho):
        super().__init__()
        self.project = project
        self.editor = editor
        self.register_buffer("names", names)
        self.register_buffer("parent", parent)
        self.register_buffer("anchors", anchors)
        self.register_buffer("bank", bank)
        self.register_buffer("rho", rho)
        self.register_buffer("alpha", names.new_zeros(()))

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        d = state["names"].shape[1]
        model = cls(nn.Linear(d, d), QueryEditor(d),
                    *(state[k] for k in ("names", "parent", "anchors", "bank", "rho")))
        model.load_state_dict(state)
        return model.to(device).eval().requires_grad_(False)

    def concepts(self, x, m, *, center):
        """The dot product of query and centered gallery features equals h(q, g)."""
        n = len(self.parent)
        branches = torch.arange(len(self.names) - n, device=x.device)[:, None] == self.parent
        uniform = branches.sum(1)[self.parent].reciprocal()
        rho = self.rho[m]
        result = []
        for batch in x.split(2048):
            z = self.project(batch)
            dist = (1 - rho) * distance(z, self.anchors) + rho * distance(z, self.bank[m])
            logits = (batch @ self.names.T) / NAME_TEMP - dist / PROTOTYPE_TEMP
            mass = logits[:, n:].softmax(1)[:, self.parent]
            probs = logits[:, None, :n].masked_fill(~branches, -1e9).softmax(-1) * branches
            conditional = (probs / probs.sum(-1, keepdim=True).clamp_min(1e-8)).sum(1)
            result.append(mass * (conditional - uniform if center else conditional))
        return torch.cat(result)

    @torch.no_grad()
    def forward(self, queries, gallery, m):
        """Return [Q, min(TOP_K, G)] indices for unit-length [Q,D] and [G,D] inputs."""
        if m not in (0, 1):
            raise ValueError("Use m=0 for image queries or m=1 for text queries.")
        for name, x in (("queries", queries), ("gallery", gallery)):
            d = self.names.shape[1]
            if not torch.is_tensor(x) or x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != d:
                raise ValueError(f"{name} must be a nonempty tensor of shape [N, {d}].")
            if x.device != self.names.device or x.dtype != self.names.dtype:
                raise ValueError(f"{name} must use {self.names.dtype} on {self.names.device}.")
        # Match CLIP tie ordering in the benchmark, then keep only its top 200.
        pool = torch.cat([(q @ gallery.T).topk(min(5000, len(gallery)), dim=1).indices[:, :TOP_K]
                          for q in queries.split(128)])
        unique, inverse = pool.unique(sorted=True, return_inverse=True)
        left = self.concepts(queries, m, center=False)
        right = self.concepts(gallery[unique], 1 - m, center=True)
        edited = self.editor.edit(queries, m)
        ranked = []
        for start in range(0, len(queries), 128):
            sl = slice(start, start + 128)
            base = torch.einsum("bd,bkd->bk", edited[sl], gallery[pool[sl]])
            agreement = torch.einsum("bd,bkd->bk", left[sl], right[inverse[sl]])
            ranked.append(pool[sl].gather(1, rerank(base, agreement, self.alpha)))
        return torch.cat(ranked)


# Federated calibration of a single scalar

def fitting_rows(ids, labels, rng):
    """Exclude the local holdout from scalar fitting while preserving label support."""
    local = labels[ids]
    remaining = local.sum(0)
    keep = np.ones(len(ids), dtype=bool)
    quota = int(len(ids) * CAL_HOLDOUT)
    for i in rng.permutation(len(ids)):
        if quota == 0:
            break
        if local[i].any() and (remaining[local[i]] > 1).all():
            keep[i] = False
            remaining[local[i]] -= 1
            quota -= 1
    return ids[keep]


def sibling_pairs(train, edited, fine, coarse, m, q, ids):
    """Keep the best positive and best sibling negative per band in the base top 100."""
    pool = local_candidates(train, m, q, ids, TOP_K)
    scores = torch.einsum("bd,bkd->bk", edited[m, q], train[1 - m, pool])
    order = scores.argsort(dim=1, descending=True, stable=True)[:, :CAL_TOP_K]
    pool = pool.gather(1, order)
    group = bands(scores, FIT_WIDTH).gather(1, order)
    # Compress nonconsecutive band IDs into consecutive column indices.
    group = F.pad((group[:, 1:] != group[:, :-1]).long(), (1, 0)).cumsum(1)
    positive = (fine[q, None] * fine[pool]).sum(2) > 0
    sibling = ((coarse[q, None] * coarse[pool]).sum(2) > 0) & ~positive
    k = pool.shape[1]
    ranks = torch.arange(k, device=q.device).expand_as(pool)

    def first(mask):
        return torch.full_like(pool, k).scatter_reduce_(1, group, ranks.masked_fill(~mask, k), "amin")

    p, n = first(positive), first(sibling)
    r, b = ((p < k) & (n < k)).nonzero(as_tuple=True)
    return torch.stack((q[r], pool[r, p[r, b]], pool[r, n[r, b]]), dim=1)


def fit_weight(margins):
    """Average client scalars by the number of calibration pairs."""
    if not margins:
        warnings.warn("No calibration pairs found. Hierarchy correction is disabled (alpha = 0).",
                      RuntimeWarning, stacklevel=2)
        return 0.0
    alpha = margins[0].new_tensor(ALPHA_INIT)
    total = sum(map(len, margins))
    for _ in range(CAL_ROUNDS):
        updates = []
        for pairs in margins:
            base, delta = pairs.T
            local = alpha
            for _ in range(CAL_STEPS):
                prob = torch.sigmoid(-(base + local * delta) / CAL_TEMP)
                grad = -(delta * prob).mean() / CAL_TEMP
                local = (local - CAL_LR * grad).clamp(0, ALPHA_MAX)
            updates.append(local * len(pairs))
        alpha = torch.stack(updates).sum() / total
    return alpha


@torch.no_grad()
def calibrate(model, train, fine, coarse, clients, triplets, seed):
    rng = np.random.default_rng([seed, 7613])
    labels = fine.bool().cpu().numpy()
    edited = torch.stack([model.editor.edit(train[m], m) for m in (0, 1)])
    left = [model.concepts(train[m], m, center=False) for m in (0, 1)]
    right = [model.concepts(train[m], m, center=True) for m in (0, 1)]
    margins = []
    for c, indices in enumerate(clients):
        if len(modalities(c)) < 2:
            continue
        if coarse_only(c):
            if c not in triplets:
                continue
        else:
            fit = fitting_rows(indices, labels, rng)
            if len(fit) < 2:
                continue
            ids = torch.as_tensor(fit, device=train.device)
        local = []
        for m in (0, 1):
            if coarse_only(c):
                rows = triplets[c][triplets[c][:, 0] == m, 1:]
            else:
                rows = torch.cat([sibling_pairs(train, edited, fine, coarse, m, q, ids)
                                  for q in ids.split(96)])
            if not len(rows):
                continue
            q, p, n = rows.T
            base = (edited[m, q] * (train[1 - m, p] - train[1 - m, n])).sum(1)
            other = right[1 - m][torch.stack((p, n), dim=1)]
            h = torch.einsum("bd,bkd->bk", left[m][q], other)
            pairs = torch.stack((base, h[:, 0] - h[:, 1]), dim=1)
            if coarse_only(c):
                pairs = pairs[base.abs() < FIT_WIDTH]
            if len(pairs):
                local.append(pairs)
        if local:
            margins.append(torch.cat(local))
    model.alpha.fill_(fit_weight(margins))
    print(f"Calibration pairs = {sum(map(len, margins))}, fitted alpha = {model.alpha.item():.6f}")


def fit(train, fine, names, parent, rng, seed):
    torch.manual_seed(seed)
    clients = partition(fine.bool().cpu().numpy(), rng)
    coarse = (fine @ F.one_hot(parent).float() > 0).float()
    project, anchors = fit_hierarchy(names, parent)
    bank, rho = aggregate(project, anchors, train, fine, coarse, clients)
    triplets = mine_triplets(train, fine, coarse, clients, rng, seed)
    editor = train_editor(train, triplets)
    model = FedCLUE(project, editor, F.normalize(names, dim=1), parent, anchors, bank, rho)
    calibrate(model, train, fine, coarse, clients, triplets, seed)
    return model.eval()


def average_precision(hits, counts):
    """AP@100 and AP@200 with the full gallery relevance count."""
    ranks = torch.arange(1, hits.shape[1] + 1, device=hits.device)
    precision = hits.cumsum(1) / ranks * hits
    return torch.stack([precision[:, :k].sum(1) / counts.clamp(1, k) for k in (100, 200)], dim=1)


@torch.no_grad()
def evaluate(model, views, labels, query, gallery):
    q_labels, g_labels = labels[query], labels[gallery]
    scores = []
    for m in (0, 1):
        ranked = model(views[m, query], views[1 - m, gallery], m)
        aps = []
        for q, ids in zip(q_labels.split(128), ranked.split(128)):
            relevant = q @ g_labels.T > 0
            aps.append(average_precision(relevant.gather(1, ids), relevant.sum(1)))
        scores.append(torch.cat(aps).double().mean(0) * 100)
    print("Task   mAP@100   mAP@200  (%)")
    for task, score in zip(("I->T", "T->I", "Avg."), [*scores, sum(scores) / 2]):
        print(f"{task}   {score[0]:7.3f}   {score[1]:7.3f}")


def load_cache(path, device):
    with np.load(path, allow_pickle=False) as data:
        views = np.stack((data["image"], data["text"]))
        labels, names, parents = data["labels"], data["anchors"], data["parents"].tolist()
    groups = list(dict.fromkeys(parents))
    if views.ndim != 3 or labels.shape != (views.shape[1], len(parents)):
        raise ValueError("Expected aligned [N,D] features, [N,C] labels and [C] parents.")
    if names.shape != (len(parents) + len(groups), views.shape[2]):
        raise ValueError("Expected one anchor per leaf followed by one per unique parent.")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(views).all() or not np.isfinite(names).all():
        raise ValueError("Labels must be binary and features and anchors must be finite.")
    parent = torch.tensor([groups.index(p) for p in parents], device=device)
    views = F.normalize(torch.as_tensor(views, dtype=torch.float32, device=device), dim=-1)
    return views, labels, torch.as_tensor(names, dtype=torch.float32, device=device), parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", help="NumPy .npz feature cache")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--train", type=int, default=N_TRAIN)
    parser.add_argument("--query", type=int, default=N_QUERY)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save", type=Path, help="Save the fitted model to a new file")
    args = parser.parse_args()
    if args.save is not None:
        if args.save.exists() or args.save.is_symlink():
            parser.error(f"Refusing to overwrite {args.save}. Choose a new --save path.")
        if not args.save.parent.is_dir():
            parser.error(f"Output directory does not exist: {args.save.parent}")
    torch.set_num_threads(2)
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    views, labels, names, parent = load_cache(args.cache, args.device)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(labels))
    query, gallery = order[:args.query], order[args.query:]
    train = gallery[labels[gallery].any(1)][:args.train]
    if min(args.query, args.train) < 1 or len(train) != args.train:
        parser.error("Check split sizes. The gallery needs at least --train labeled rows.")
    labels = torch.as_tensor(labels, dtype=torch.float32, device=args.device)
    model = fit(views[:, train], labels[train], names, parent, rng, args.seed)
    if args.save is not None:
        with args.save.open("xb") as output:
            torch.save(model.state_dict(), output)
    evaluate(model, views, labels, query, gallery)


if __name__ == "__main__":
    main()
