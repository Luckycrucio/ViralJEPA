"""exp04 JEPA pretraining of the exp01 CNN-Transformer on corpus_v3, with a CLS token inside the
encoder that gets its own sequence-level objectives. A frozen linear probe on ViraMiner tracks
progress, on the CLS output (what the classifier reads) and on the mean-pooled tokens.

Why exp03 failed: its variance hinge sat on the mean of the encoder's tokens, and context and
target saw the same window. A mean of 150 LayerNorm'd tokens only varies across the batch if the
tokens point the same way, so they collapsed onto one vector per sequence (token similarity
0.97), and the covariance penalty spread those vectors into a near-isotropic, input-sensitive
code (RankMe 285/288, targets of different sequences near-orthogonal: jepa_constant 0.89). The
probe fell from 0.80 to 0.58 AUROC, below a random encoder's composition-like features.

Changes from exp03:
  - a CLS token is prepended before the Transformer (Viraminer3), and the classifier reads it
    directly instead of adding its own CLS attention layer;
  - two views per step: window A, and window B cut from the same record (genome, contig or
    chromosome; `--views window` uses A again), each with its own RC/shift augmentation. Same-
    genome positives are what DNABERT-S uses; they reward what windows of one organism share
    (composition, codon usage), which is the signal viral detection rests on. No category or
    label is ever shown to the model, only which windows share a record;
  - CLS objective, BYOL-style: the masked A's CLS -> projector -> predictor must match the EMA
    target's projected CLS of the clean B (cosine);
  - the VICReg variance/covariance terms act on the CLS projector output (as in VICReg, on the
    expander, not on the representation) and no longer on pooled tokens, so tokens are free to
    differ from each other;
  - CLS composition target: the masked A's CLS predicts the 4-mer profile (both strands) of B
    (KL). Label-free, and aimed at what a random encoder already gets right;
  - token JEPA predicts every masked span token (I-JEPA) instead of the span mean, against
    data2vec targets: the mean of the target's last `--target-blocks` block outputs, each
    LayerNorm'd without affine parameters; MSE loss;
  - masking (spans + scattered MLM tokens) and the MLM objective are unchanged."""

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from model import (GlobalPredictor, JEPAPredictor, ViralJEPAEncoder, augment, autocast, load_corpus, mlp, one_hot,
                   parameter_count, read_csv, reverse_complement)


def span_mask(batch_size, token_count, progress, device):
    """JEPA spans: 1-2 spans covering 10-20% of tokens at the start, rising linearly to 1-4 spans
    covering 20-30% at the end. Spans never overlap, so the coverage is exact."""
    low, high = 0.10 + 0.10 * progress, 0.20 + 0.10 * progress
    spans = torch.randint(1, 3 + round(2 * progress), (batch_size, 1), device=device)
    masked = ((low + (high - low) * torch.rand(batch_size, 1, device=device)) * token_count).round().long()
    slot = torch.arange(4, device=device)
    active = slot < spans
    length = torch.where(active, masked // spans + (slot < masked % spans).long(), 0)
    # Spread the unmasked tokens over the gaps before each span: sorted cut points in [0, unmasked].
    unmasked = token_count - masked
    cuts = torch.where(active, (torch.rand(batch_size, 4, device=device) * (unmasked + 1)).floor().long(), unmasked)
    starts = cuts.sort(1).values + length.cumsum(1) - length
    position = torch.arange(token_count, device=device)
    return ((position >= starts[..., None]) & (position < (starts + length)[..., None])).any(1)


def scattered_mask(span, rate):
    """MLM tokens: single tokens outside the JEPA spans, each with probability `rate`. Their
    neighbours stay visible, so the masked bases are predictable from local context."""
    return (torch.rand(span.shape, device=span.device) < rate) & ~span


def partner(index, group_start, group_size, views=1):
    """`views` other windows of the same record, shape (views, batch), plus a per-window mask that
    is False where the record holds a single window. The corpus is sorted by group, so a group is
    the range [start, start + size).

    Singletons (4.81% of corpus_v5 draws, all of them ViraMiner, whose every window is its own
    record) get the window itself, as before, but the mask now lets the caller drop them from the
    sequence-level loss instead of training it to predict A from A -- a plain augmentation
    invariance that the global term was silently averaging in.

    Drawing `views` partners rather than one averages the global loss over several windows of the
    same record, which is the cheapest way to cut the variance of the noisiest term: the partners
    only ever pass through the no-grad target encoder."""
    start, size = group_start[index], group_size[index]
    draw = torch.rand(views, len(index), device=index.device)
    other = start + (draw * (size - 1)).long()
    other = other + (other >= index).long()  # skip the window itself
    return torch.where(size > 1, other, index), size > 1


def kmer_profile(codes, k=4):
    """Frequencies of the 4^k k-mers over both strands of each window; k-mers with N are skipped."""
    codes = codes.long()
    weights = 4 ** torch.arange(k - 1, -1, -1, device=codes.device)
    counts = torch.zeros(len(codes), 4 ** k, device=codes.device)
    for strand in (codes, reverse_complement(codes)):
        kmers = strand.unfold(1, k, 1)
        counts.scatter_add_(1, (kmers.clamp(max=3) * weights).sum(-1), (kmers < 4).all(-1).float())
    return counts / counts.sum(1, keepdim=True).clamp(min=1)


def variance_hinge(z, gamma):
    """VICReg variance: mean over dimensions of max(0, gamma - std across the batch)."""
    return F.relu(gamma - torch.sqrt(z.float().var(0) + 1e-4)).mean()


def covariance_penalty(z):
    """VICReg covariance: sum of squared off-diagonal covariances divided by d."""
    z = z.float() - z.float().mean(0)
    cov = z.T @ z / (len(z) - 1)
    return (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / z.shape[1]


@torch.no_grad()
def update_ema(online, target, momentum):
    online_params, target_params = list(online.parameters()), list(target.parameters())
    torch._foreach_mul_(target_params, momentum)
    torch._foreach_add_(target_params, online_params, alpha=1 - momentum)


def lr_at(step, args):
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def embed(encoder, codes, device, batch_size=1024):
    """CLS and mean-pooled token features of clean windows, each averaged over both strands."""
    encoder.eval()
    cls_features, mean_features = [], []
    for start in range(0, len(codes), batch_size):
        batch = codes[start : start + batch_size].to(device)
        with autocast(device):
            forward = encoder(one_hot(batch))
            reverse = encoder(one_hot(reverse_complement(batch)))
        cls_features.append(((forward[0] + reverse[0]) / 2).float().cpu())
        mean_features.append(((forward[1].mean(1) + reverse[1].mean(1)) / 2).float().cpu())
    return torch.cat(cls_features).numpy(), torch.cat(mean_features).numpy()


def rankme(features):
    singular = np.linalg.svd(features - features.mean(0), compute_uv=False)
    p = singular / singular.sum() + 1e-12
    return float(np.exp(-(p * np.log(p)).sum()))


def fit_probe(train_x, train_y, evaluation_x, evaluation_y, prefix):
    scaler = StandardScaler().fit(train_x)
    probe = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(train_x), train_y)
    scores = probe.decision_function(scaler.transform(evaluation_x))
    return {
        f"{prefix}probe_auroc": float(roc_auc_score(evaluation_y, scores)),
        f"{prefix}probe_ap": float(average_precision_score(evaluation_y, scores)),
        f"{prefix}rankme": rankme(evaluation_x),
        f"{prefix}feature_std": float(evaluation_x.std(0).mean()),
    }


def linear_probe(encoder, train, evaluation, device):
    """Logistic regression on frozen features; AUROC/AP on the evaluation split, for the CLS output
    (unprefixed keys) and the mean-pooled tokens (`mean_` keys)."""
    train_cls, train_mean = embed(encoder, train[0], device)
    evaluation_cls, evaluation_mean = embed(encoder, evaluation[0], device)
    return {**fit_probe(train_cls, train[1], evaluation_cls, evaluation[1], ""),
            **fit_probe(train_mean, train[1], evaluation_mean, evaluation[1], "mean_")}


# ------------------------------------------------------- genome consistency (GCS)
#
# Does the encoder actually place windows of one genome near each other? The pretext losses cannot
# answer that: they fall as the predictor gets better at the *average* window, and three exp07
# seeds reached near-identical loss and probe scores while differing 5.7 AUROC points on the unseen
# family. GCS measures the property directly, on records the pretraining sampler never sees, with
# no label, no fine-tuning and no evaluation set of any kind -- so it can rank pretraining runs on
# its own, before a single classifier is trained.
#
# Reference points on the same axis, measured on corpus_v5 with centred 4-mer profiles (what plain
# composition already achieves, so the encoder has to beat them): AUC 0.805 overall, 0.814
# bacteria, 0.800 virus_eukaryotic, 0.780 virus_prokaryotic, 0.518 human; alignment 0.203 overall.


def build_gcs_probe(path, groups, starts, categories, category_names, held_out, records, per_record, rng):
    """A fixed probe set drawn from the held-out records, written once per run and reused by every
    seed, so the numbers are comparable across seeds and across experiments."""
    if Path(path).exists():
        return dict(np.load(path, allow_pickle=False))
    eligible = np.flatnonzero(held_out)
    order = eligible[np.argsort(groups[eligible], kind="stable")]
    bounds = np.flatnonzero(np.r_[True, groups[order][1:] != groups[order][:-1]])
    sizes = np.diff(np.r_[bounds, len(order)])
    usable = np.flatnonzero(sizes >= per_record)
    # Stratify across categories, so human (25 records) and the viral categories both appear.
    chosen = []
    by_category = categories[order][bounds[usable]]
    for value in np.unique(by_category):
        members = usable[by_category == value]
        quota = max(1, round(records * len(members) / len(usable)))
        chosen.append(rng.choice(members, min(quota, len(members)), replace=False))
    chosen = np.concatenate(chosen)
    index = np.concatenate([rng.choice(order[bounds[c] : bounds[c] + sizes[c]], per_record, replace=False)
                            for c in chosen])
    probe = {"index": index, "group": groups[index], "start": starts[index], "category": categories[index],
             "category_names": np.array(category_names)}
    np.savez(path, **probe)
    return probe


def auc_from_samples(positive, negative):
    """P(a positive scores above a negative), rank form."""
    if not len(positive) or not len(negative):
        return float("nan")
    ranks = pd.Series(np.concatenate([positive, negative])).rank().to_numpy()
    n = len(positive)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(negative)))


def gcs_pairs(group, start, category, rng, min_gap, count):
    """Index pairs sharing a record and at least `min_gap` bp apart, and pairs from different
    records of the same category. The gap matters: windows are 300 bp, so a closer partner shares
    literal sequence, and overlapping pairs score 0.60-0.68 in every category -- including human,
    whose true value is 0.10 -- which would be copying, not genome consistency."""
    within_a, within_b, between_a, between_b = [], [], [], []
    for value in np.unique(group):
        members = np.flatnonzero(group == value)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                if abs(int(start[members[i]]) - int(start[members[j]])) >= min_gap:
                    within_a.append(members[i])
                    within_b.append(members[j])
    within_a, within_b = np.array(within_a, int), np.array(within_b, int)
    for value in np.unique(category):
        members = np.flatnonzero(category == value)
        if len(members) < 2:
            continue
        quota = max(1, round(count * len(members) / len(category)))
        left, right = rng.choice(members, quota), rng.choice(members, quota)
        keep = group[left] != group[right]
        between_a.append(left[keep])
        between_b.append(right[keep])
    return within_a, within_b, np.concatenate(between_a), np.concatenate(between_b)


@torch.no_grad()
def retrieval_at_1(features, group, device, chunk=2048):
    """Fraction of windows whose nearest neighbour in the probe set shares its record."""
    x = torch.from_numpy(features).to(device)
    g = torch.from_numpy(group.astype(np.int64)).to(device)
    hits, total = 0, 0
    for start in range(0, len(x), chunk):
        block = x[start : start + chunk]
        similarity = block @ x.T
        similarity[torch.arange(len(block), device=device), torch.arange(start, start + len(block), device=device)] = -2
        nearest = similarity.argmax(1)
        hits += int((g[nearest] == g[start : start + len(block)]).sum())
        total += len(block)
    return hits / max(1, total)


def gcs_block(features, probe, device, rng, min_gap, prefix):
    """GCS for one feature set (CLS or mean-pool), overall and per category."""
    group, start, category = probe["group"], probe["start"], probe["category"]
    names = list(probe["category_names"])
    features = features.astype(np.float64)
    for value in np.unique(category):                       # centre per category, then L2-normalise
        mask = category == value
        features[mask] -= features[mask].mean(0, keepdims=True)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    features = features.astype(np.float32)

    wa, wb, ba, bb = gcs_pairs(group, start, category, rng, min_gap, 200_000)
    within = (features[wa] * features[wb]).sum(1)
    between = (features[ba] * features[bb]).sum(1)
    gap = np.abs(start[wa].astype(np.int64) - start[wb].astype(np.int64))
    out = {
        f"{prefix}gcs_auc": auc_from_samples(within, between),
        f"{prefix}gcs_align": float(within.mean() - between.mean()),
        f"{prefix}gcs_retrieval1": retrieval_at_1(features, group, device),
        f"{prefix}uniformity": float(between.mean()),
    }
    # Near vs far: a model that only wins on near pairs has learned local sequence continuity, not
    # which genome a window came from.
    for label, keep in (("near", gap < 1_000), ("far", gap >= 10_000)):
        out[f"{prefix}gcs_auc_{label}"] = auc_from_samples(within[keep], between)
    for value in np.unique(category):
        name = names[int(value)]
        keep_w, keep_b = category[wa] == value, category[ba] == value
        out[f"{prefix}gcs_auc_{name}"] = auc_from_samples(within[keep_w], between[keep_b])
        out[f"{prefix}gcs_align_{name}"] = float(within[keep_w].mean() - between[keep_b].mean()) \
            if keep_w.any() and keep_b.any() else float("nan")
    return out


def genome_consistency(encoder, codes, probe, device, min_gap=300, seed=0):
    """GCS of one encoder on the held-out probe set, for the CLS output and the mean-pooled
    tokens. Features are RC-averaged, as in the linear probe."""
    cls_features, mean_features = embed(encoder, codes, device)
    rng = np.random.default_rng(seed)
    return {**gcs_block(cls_features, probe, device, rng, min_gap, ""),
            **gcs_block(mean_features, probe, device, np.random.default_rng(seed), min_gap, "mean_")}


def kmer_gcs(codes, probe, device, min_gap=300, seed=0):
    """The same score computed on raw 4-mer profiles: the floor that composition alone reaches."""
    profiles = []
    for start in range(0, len(codes), 4096):
        profiles.append(kmer_profile(codes[start : start + 4096].to(device)).float().cpu().numpy())
    return gcs_block(np.concatenate(profiles), probe, device, np.random.default_rng(seed), min_gap, "")


def save_plots(out_dir):
    history = pd.read_csv(out_dir / "history.csv")
    probes = pd.read_csv(out_dir / "probe_history.csv")
    fig, axes = plt.subplots(1, 5, figsize=(25, 4.5))
    for column in ("jepa", "jepa_constant", "global", "global_constant", "kmer", "kmer_constant", "mlm",
                   "variance", "covariance"):
        axes[0].plot(history["step"], history[column], label=column)
    axes[0].set(title="Loss terms (unweighted)", xlabel="step", yscale="log")
    axes[0].legend(fontsize=7)
    axes[1].plot(history["step"], history["token_similarity"], label="token similarity")
    axes[1].plot(history["step"], history["mlm_accuracy"], label="MLM accuracy")
    axes[1].set(title="Token similarity / MLM accuracy", xlabel="step")
    axes[1].legend()
    axes[2].plot(probes["step"], probes["probe_ap"], marker="o", label="CLS val AP")
    axes[2].plot(probes["step"], probes["mean_probe_ap"], marker="o", label="mean-pool val AP")
    axes[2].axhline(probes["probe_ap"].iloc[0], color="gray", ls="--", label="random init (CLS)")
    axes[2].set(title="Frozen linear probe (fullset_validation)", xlabel="step")
    axes[2].legend()
    axes[3].plot(probes["step"], probes["rankme"], marker="o", label="CLS")
    axes[3].plot(probes["step"], probes["mean_rankme"], marker="o", label="mean-pool")
    axes[3].set(title="RankMe of features (max 288)", xlabel="step")
    axes[3].legend()
    if "gcs_auc" in probes:
        for column, label in (("gcs_auc", "CLS, all pairs"), ("gcs_auc_near", "CLS, < 1 kb"),
                              ("gcs_auc_far", "CLS, > 10 kb"), ("mean_gcs_auc", "mean-pool, all pairs")):
            if column in probes:
                axes[4].plot(probes["step"], probes[column], marker="o", label=label)
        axes[4].axhline(0.805, color="gray", ls="--", label="4-mer floor (corpus_v5)")
        axes[4].axhline(0.5, color="black", ls=":", lw=0.8)
        axes[4].set(title="Genome consistency, held-out records", xlabel="step", ylabel="AUC")
        axes[4].legend(fontsize=7)
    if "align_gap" in history:
        twin = axes[1].twinx()
        twin.plot(history["step"], history["align_gap"], color="tab:red", lw=0.8, label="alignment gap")
        twin.set_ylabel("alignment gap")
        twin.legend(fontsize=7, loc="lower right")
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "pretrain_curves.png", dpi=150)
    plt.close(fig)


def pretrain_dir(save_dir, seed):
    """Output folder of one pretraining seed: <save-dir>/pretrain_s<seed>. Runs made before
    multi-seed pretraining kept a single <save-dir>/pretrain; that folder is still used when it
    already holds an encoder, so exp04/exp05/exp06 resume and skip exactly as before."""
    legacy = Path(save_dir) / "pretrain"
    if seed == 0 and (legacy / "encoder.pt").exists():
        return legacy
    return Path(save_dir) / f"pretrain_s{seed}"


def main():
    args = parse_args()
    out_dir = pretrain_dir(args.save_dir, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "encoder.pt").exists():
        print("Pretraining already finished:", out_dir / "encoder.pt")
        return
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    started = time.time()
    corpus, groups, starts, categories, category_names = load_corpus(
        args.corpus_dir, Path(args.save_dir) / "corpus_codes.npy")
    if args.max_windows:
        corpus, groups, starts, categories = (a[: args.max_windows] for a in (corpus, groups, starts, categories))
    # Sort by group, so that each group is a contiguous range of rows.
    order = np.argsort(groups, kind="stable")
    corpus, groups, starts, categories = corpus[order], groups[order], starts[order], categories[order]
    _, first, inverse, size = np.unique(groups, return_index=True, return_inverse=True, return_counts=True)
    group_start = torch.from_numpy(first[inverse]).to(device)
    group_size = torch.from_numpy(size[inverse]).to(device)

    # Records held out of training for the genome-consistency probe. The draw is seeded on the
    # corpus alone, never on --seed, so all pretraining seeds hold out the same records and their
    # GCS numbers are directly comparable.
    unique_groups = np.unique(groups)
    reserved = unique_groups[np.random.default_rng(20_251_221).random(len(unique_groups)) < args.gcs_holdout]
    held_out = np.isin(groups, reserved)
    gcs_probe = build_gcs_probe(Path(args.save_dir) / "gcs_probe.npz", groups, starts, categories,
                                category_names, held_out, args.gcs_records, args.gcs_windows,
                                np.random.default_rng(7))

    window_start = torch.from_numpy(starts).to(device)
    window_category = torch.from_numpy(categories.astype(np.int64)).to(device)
    corpus = torch.from_numpy(corpus).to(device)
    trainable = torch.from_numpy(np.flatnonzero(~held_out)).to(device)
    gcs_codes = corpus[torch.from_numpy(gcs_probe["index"]).to(device)]
    print(f"Corpus: {len(corpus):,} windows in {len(size):,} records ({int((size == 1).sum()):,} single-window), "
          f"loaded in {time.time() - started:.0f} s")
    print(f"GCS: {len(gcs_probe['index']):,} windows from {len(np.unique(gcs_probe['group'])):,} held-out records; "
          f"{len(trainable):,} windows left for training", flush=True)

    data = Path(args.data_path)
    _, train_codes, train_labels = read_csv(data / "fullset_train.csv")
    _, val_codes, val_labels = read_csv(data / "fullset_validation.csv")
    _, test_codes, test_labels = read_csv(data / "fullset_test.csv")
    subset = rng.choice(len(train_codes), min(args.probe_train_size, len(train_codes)), replace=False)
    probe_train = (torch.from_numpy(train_codes[subset]), train_labels[subset])
    probe_val = (torch.from_numpy(val_codes), val_labels)

    dim = 288
    encoder = ViralJEPAEncoder(transformer_dim=dim).to(device)
    projector = mlp(dim, args.projector_dim, args.projector_dim).to(device)
    target = deepcopy(nn.ModuleList([encoder, projector])).requires_grad_(False).eval()
    target_encoder, target_projector = target
    predictor = JEPAPredictor(dim, encoder.token_count).to(device)
    global_predictor = GlobalPredictor(args.projector_dim).to(device)
    kmer_head = nn.Linear(dim, 4 ** 4).to(device)
    mlm_head = nn.Linear(dim, 2 * 4).to(device)  # 2 bases per token (stem stride 2)
    online = nn.ModuleList([encoder, predictor, mlm_head, projector, global_predictor, kmer_head])
    no_decay_names = ("pos", "mask_token", "cls_token")
    decay = [p for n, p in online.named_parameters() if p.ndim >= 2 and not any(s in n for s in no_decay_names)]
    no_decay = [p for n, p in online.named_parameters() if not (p.ndim >= 2 and not any(s in n for s in no_decay_names))]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )
    print(f"Encoder {parameter_count(encoder):,} | predictor {parameter_count(predictor):,} | "
          f"projector + global predictor {parameter_count(projector) + parameter_count(global_predictor):,} parameters")

    checkpoint_path = out_dir / "checkpoint.pt"
    step, history, probes = 0, [], []
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device)
        online.load_state_dict(state["online"])
        target.load_state_dict(state["target"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        # The CSVs are written more often than the checkpoint: drop rows logged after it.
        history = [row for row in pd.read_csv(out_dir / "history.csv").to_dict("records") if row["step"] <= step]
        probes = [row for row in pd.read_csv(out_dir / "probe_history.csv").to_dict("records") if row["step"] <= step]
        print(f"Resumed at step {step}")
    else:
        probes.append({"step": 0, **linear_probe(target_encoder, probe_train, probe_val, device),
                       **genome_consistency(target_encoder, gcs_codes, gcs_probe, device, args.gcs_min_gap, args.seed)})
        pd.DataFrame(probes).to_csv(out_dir / "probe_history.csv", index=False)
        print("Random init probe:", probes[-1])

    log_columns = (("loss", "jepa", "jepa_constant", "global", "global_constant", "global_shuffled", "align_gap",
                    "kmer", "kmer_constant", "mlm", "mlm_accuracy", "variance", "covariance", "cls_std",
                    "token_similarity", "mask_ratio", "distinct_views")
                   + tuple(f"global_{name}" for name in category_names))
    token_count = encoder.token_count
    order = trainable[torch.randperm(len(trainable), device=device)]
    cursor = (step * args.batch_size) % len(trainable)
    running, window_started = [], time.time()

    while step < args.steps:
        if cursor + args.batch_size > len(trainable):
            order, cursor = trainable[torch.randperm(len(trainable), device=device)], 0
        index = order[cursor : cursor + args.batch_size]
        cursor += args.batch_size
        if args.views == "record":
            others, has_partner = partner(index, group_start, group_size, args.views_per_record)
        else:
            others = index.expand(args.views_per_record, -1)
            has_partner = torch.ones(len(index), dtype=torch.bool, device=device)
        view_a = augment(corpus[index])
        views_b = [augment(corpus[other]) for other in others]
        # Genomic separation of each (A, B) pair, which conditions the global predictor.
        log_distance = torch.log1p((window_start[others] - window_start[index][None]).abs().float())
        batch_category = window_category[index]
        progress = step / args.steps
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args)
        momentum = args.ema_start + (args.ema_end - args.ema_start) * progress

        span = span_mask(len(view_a), token_count, progress, device)
        mlm_tokens = scattered_mask(span, args.mlm_rate)
        token_mask = span | mlm_tokens
        with autocast(device):
            # Hidden bases become N before the stem (no visible token's convolution sees them) and hidden
            # tokens become the mask token after it.
            context_cls, context = encoder(one_hot(view_a.masked_fill(token_mask.repeat_interleave(2, dim=1), 4)),
                                           token_mask)
            with torch.no_grad():
                _, target_tokens, blocks = target_encoder(one_hot(view_a), return_blocks=args.target_blocks)
                tokens_target = torch.stack([F.layer_norm(b.float(), b.shape[-1:]) for b in blocks]).mean(0)
                # One target per partner view: (views, batch, projector_dim).
                target_z = torch.stack([target_projector(target_encoder(one_hot(v))[0]).float() for v in views_b])
                composition = kmer_profile(views_b[0])

            # Token JEPA: every masked span token, against the data2vec target. jepa_constant is the loss
            # of predicting the batch-mean target at each position.
            predicted = predictor(context_cls, context, token_mask).float()
            jepa = (predicted - tokens_target).pow(2).mean(-1)[span].mean()
            jepa_constant = (tokens_target - tokens_target.mean(0, keepdim=True)).pow(2).mean(-1)[span].mean()

            # CLS: BYOL-style prediction of the other view's target CLS, VICReg on the projector output,
            # and the other view's 4-mer profile.
            z = projector(context_cls).float()
            # Each partner is predicted with its own separation, and only windows whose record has
            # more than one window count: a singleton's "partner" is the window itself, which would
            # train an augmentation invariance rather than genome consistency.
            weight = has_partner.float()
            total_weight = weight.sum().clamp(min=1.0)
            predicted_z = torch.stack([global_predictor(z, log_distance[v]).float() for v in range(len(views_b))])
            pair_cosine = F.cosine_similarity(predicted_z, target_z, dim=-1).mean(0)        # (batch,)
            global_loss = 1 - (pair_cosine * weight).sum() / total_weight
            flat_target = target_z.reshape(-1, target_z.shape[-1])
            global_constant = 1 - (F.cosine_similarity(flat_target.mean(0), target_z, dim=-1).mean(0)
                                   * weight).sum() / total_weight
            # Same prediction scored against another window's target: the gap between the two is
            # how much of the global term is genome-specific rather than generic.
            global_shuffled = 1 - (F.cosine_similarity(predicted_z, target_z.roll(1, dims=1), dim=-1).mean(0)
                                   * weight).sum() / total_weight
            variance, covariance = variance_hinge(z, args.var_gamma), covariance_penalty(z)
            kmer = F.kl_div(F.log_softmax(kmer_head(context_cls).float(), -1), composition, reduction="batchmean")
            kmer_constant = F.kl_div(composition.mean(0, keepdim=True).clamp(min=1e-8).log().expand_as(composition),
                                     composition, reduction="batchmean")

            logits = mlm_head(context).float().view(len(view_a), -1, 4)
            bases = view_a.long().masked_fill(~mlm_tokens.repeat_interleave(2, dim=1) | (view_a == 4), -100)
            mlm = F.cross_entropy(logits.reshape(-1, 4), bases.reshape(-1), ignore_index=-100)

            loss = (args.jepa_weight * jepa + args.global_weight * global_loss + args.kmer_weight * kmer
                    + args.mlm_weight * mlm + args.var_weight * variance + args.cov_weight * covariance)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(online.parameters(), args.clip)
        optimizer.step()
        update_ema(nn.ModuleList([encoder, projector]), target, momentum)
        step += 1

        with torch.no_grad():
            accuracy = (logits.argmax(-1) == bases)[bases >= 0].float().mean()
            # Cosine between each target token and its sequence's mean: near 1 means the tokens of a
            # sequence have collapsed onto one vector (exp03: 0.97).
            target_tokens = target_tokens.float()
            token_similarity = F.cosine_similarity(target_tokens, target_tokens.mean(1, keepdim=True), dim=-1).mean()
        with torch.no_grad():
            # Per-category global loss: which categories the sequence-level term is actually
            # learning from. NaN where a category is absent from the batch, so the window mean
            # below averages only the batches that had it.
            pair_loss = 1 - pair_cosine.detach()
            per_category = []
            for value in range(len(category_names)):
                members = (batch_category == value) & has_partner
                per_category.append(pair_loss[members].mean() if bool(members.any())
                                    else torch.tensor(float("nan"), device=device))
        running.append(torch.stack([loss.detach(), jepa.detach(), jepa_constant, global_loss.detach(), global_constant,
                                    global_shuffled.detach(), (global_shuffled - global_loss).detach(),
                                    kmer.detach(), kmer_constant, mlm.detach(), accuracy, variance.detach(),
                                    covariance.detach(), context_cls.float().std(0).mean().detach(),
                                    token_similarity, token_mask.float().mean(), weight.mean()] + per_category))

        if step % args.log_every == 0 or step == args.steps:
            values = torch.stack(running).nanmean(0).tolist()
            elapsed = time.time() - window_started
            history.append({
                "step": step, "epoch": step * args.batch_size / len(corpus), "lr": optimizer.param_groups[0]["lr"],
                "ema_momentum": momentum, **dict(zip(log_columns, values)),
                "sequences_per_second": len(running) * args.batch_size / elapsed,
                "hours": (history[-1]["hours"] if history else 0.0) + elapsed / 3600,
            })
            running, window_started = [], time.time()
            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
            row = history[-1]
            print(f"step {step:6d} | loss {row['loss']:.4f} jepa {row['jepa']:.4f} (const {row['jepa_constant']:.4f}) "
                  f"global {row['global']:.4f} (const {row['global_constant']:.4f}, gap {row['align_gap']:+.4f}) "
                  f"kmer {row['kmer']:.4f} (const {row['kmer_constant']:.4f}) mlm {row['mlm']:.3f} "
                  f"acc {row['mlm_accuracy']:.3f} var {row['variance']:.3f} cov {row['covariance']:.4f} "
                  f"cls std {row['cls_std']:.3f} tsim {row['token_similarity']:.3f} mask {row['mask_ratio']:.2f} | "
                  f"{row['sequences_per_second']:.0f} seq/s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            probes.append({"step": step, **linear_probe(target_encoder, probe_train, probe_val, device),
                           **genome_consistency(target_encoder, gcs_codes, gcs_probe, device, args.gcs_min_gap,
                                                args.seed)})
            pd.DataFrame(probes).to_csv(out_dir / "probe_history.csv", index=False)
            print("Probe:", probes[-1], flush=True)
            torch.save({"online": online.state_dict(), "target": target.state_dict(),
                        "optimizer": optimizer.state_dict(), "step": step, "args": vars(args)}, checkpoint_path)

    # Final gate: probe on the full fullset_train, scored on fullset_test, JEPA vs random init.
    full_train = (torch.from_numpy(train_codes), train_labels)
    test = (torch.from_numpy(test_codes), test_labels)
    torch.manual_seed(args.seed)
    random_encoder = ViralJEPAEncoder(transformer_dim=dim).to(device)
    gate = {
        "random_init": linear_probe(random_encoder, full_train, test, device),
        "jepa_target_encoder": linear_probe(target_encoder, full_train, test, device),
        # Genome consistency on held-out records, with the two floors the encoder has to beat:
        # a random encoder, and raw 4-mer composition.
        "gcs_random_init": genome_consistency(random_encoder, gcs_codes, gcs_probe, device, args.gcs_min_gap, args.seed),
        "gcs_jepa_target_encoder": genome_consistency(target_encoder, gcs_codes, gcs_probe, device, args.gcs_min_gap,
                                                      args.seed),
        "gcs_kmer_profile": kmer_gcs(gcs_codes, gcs_probe, device, args.gcs_min_gap, args.seed),
        "steps": step,
        "pretrain_hours": history[-1]["hours"] if history else None,
    }
    (out_dir / "probe_test.json").write_text(json.dumps(gate, indent=2) + "\n")
    print("Test probe:", gate)
    torch.save({"target_encoder": target_encoder.state_dict(), "context_encoder": encoder.state_dict(),
                "args": vars(args)}, out_dir / "encoder.pt")
    save_plots(out_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="exp04 JEPA pretraining with a CLS token on corpus_v3")
    parser.add_argument("--corpus-dir", required=True, help="folder with pretrain_corpus_*.csv")
    parser.add_argument("--data-path", required=True, help="ViraMiner dataset folder (probe only)")
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-steps", type=int, default=3_000)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--ema-start", type=float, default=0.996)
    parser.add_argument("--ema-end", type=float, default=1.0)
    parser.add_argument("--views", choices=["record", "window"], default="record",
                        help="second view: another window of the same record, or the same window re-augmented")
    parser.add_argument("--views-per-record", type=int, default=4,
                        help="partners drawn per step; the global loss is averaged over them (target encoder only)")
    parser.add_argument("--gcs-holdout", type=float, default=0.02,
                        help="fraction of records kept out of training for the genome-consistency probe")
    parser.add_argument("--gcs-records", type=int, default=2_000, help="records in the GCS probe set")
    parser.add_argument("--gcs-windows", type=int, default=8, help="windows per record in the GCS probe set")
    parser.add_argument("--gcs-min-gap", type=int, default=300,
                        help="minimum bp between two windows of a GCS pair; below the 300 bp window length they "
                             "share sequence, which scores high without measuring genome consistency")
    parser.add_argument("--target-blocks", type=int, default=3, help="token targets: mean of the last K blocks")
    parser.add_argument("--projector-dim", type=int, default=1024)
    parser.add_argument("--jepa-weight", type=float, default=1.0)
    parser.add_argument("--global-weight", type=float, default=1.0)
    parser.add_argument("--kmer-weight", type=float, default=1.0, help="0 turns off the CLS 4-mer target")
    parser.add_argument("--mlm-weight", type=float, default=1.0)
    parser.add_argument("--mlm-rate", type=float, default=0.15, help="MLM masking rate of tokens outside the JEPA spans")
    parser.add_argument("--var-weight", type=float, default=1.0)
    parser.add_argument("--var-gamma", type=float, default=1.0, help="variance hinge target on the CLS projector output")
    parser.add_argument("--cov-weight", type=float, default=0.04)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--probe-train-size", type=int, default=50_000)
    parser.add_argument("--max-windows", type=int, default=0, help="debug: use only the first N windows")
    parser.add_argument("--seed", type=int, default=0,
                        help="pretraining seed; the run is written to <save-dir>/pretrain_s<seed>")
    return parser.parse_args()


if __name__ == "__main__":
    main()
