"""Shared model and data code for exp04: the exp01 CNN-Transformer encoder with a CLS token inside
the Transformer (as in Viraminer3), the JEPA-DNA style token predictor, the BYOL-style CLS heads,
and a GPU batch pipeline over 2-bit base codes (A=0, C=1, G=2, T=3, N=4)."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


WINDOW = 300
CODE = np.full(256, 4, dtype=np.uint8)
for index, base in enumerate(b"ACGT"):
    CODE[base] = index
    CODE[base + 32] = index


# ------------------------------------------------------------------------- data


def read_csv(path):
    """(ids, uint8 codes of shape (n, 300), int labels) from a ViraMiner-format CSV."""
    ids, sequences, labels = [], [], []
    with open(path) as handle:
        for row in csv.reader(handle):
            if len(row) == 3:
                ids.append(row[0])
                sequences.append(row[1][:WINDOW].ljust(WINDOW, "N"))
                labels.append(int(row[2]))
    raw = np.frombuffer("".join(sequences).encode(), dtype=np.uint8).reshape(len(sequences), WINDOW)
    return np.array(ids), CODE[raw], np.array(labels)


def read_ids(path):
    """Only column 0 of a ViraMiner-format CSV. Much cheaper than read_csv when an older run
    already cached the window codes and only the id-derived arrays are missing."""
    with open(path) as handle:
        return [row[0] for row in csv.reader(handle) if len(row) == 3]


def parse_ids(ids):
    """Window id = category|source|record|start|strand.

    -> int64 group (windows of one record share a group), int64 start (offset of the window in that
    record) and int8 category, plus the category names. `start` is what conditions the global
    predictor on how far apart the two views are; `category` is used only for logging and for the
    genome-consistency probe, never as a training signal."""
    fields = [i.rsplit("|", 2) for i in ids]                       # [record_key, start, strand]
    _, groups = np.unique([f[0] for f in fields], return_inverse=True)
    starts = np.array([int(f[1]) for f in fields], dtype=np.int64)
    names, categories = np.unique([i.split("|", 1)[0] for i in ids], return_inverse=True)
    return groups.astype(np.int64), starts, categories.astype(np.int8), list(names)


def load_corpus(corpus_dir, cache):
    """All pretraining windows as one uint8 array, plus, per window, its record group, its offset
    inside that record and its category. Every array is cached as .npy next to `cache`, so a run
    that already holds the exp03-exp07 codes/groups caches only parses the ids again."""
    cache = Path(cache)
    side = {name: cache.with_name(f"{cache.stem}_{name}.npy") for name in ("groups", "starts", "categories")}
    names_cache = cache.with_name(cache.stem + "_category_names.json")
    if cache.exists() and all(p.exists() for p in side.values()) and names_cache.exists():
        return (np.load(cache), np.load(side["groups"]), np.load(side["starts"]),
                np.load(side["categories"]), json.loads(names_cache.read_text()))
    shards = sorted(Path(corpus_dir).glob("pretrain_corpus_*.csv"))
    if cache.exists():                       # codes already cached: parse the ids only
        codes = np.load(cache)
        ids = [i for shard in shards for i in read_ids(shard)]
    else:
        parsed = [read_csv(shard) for shard in shards]
        codes = np.concatenate([c for _, c, _ in parsed])
        ids = [i for shard_ids, _, _ in parsed for i in shard_ids]
        np.save(cache, codes)
    groups, starts, categories, names = parse_ids(ids)
    np.save(side["groups"], groups)
    np.save(side["starts"], starts)
    np.save(side["categories"], categories)
    names_cache.write_text(json.dumps(names) + "\n")
    return codes, groups, starts, categories, names


def reverse_complement(codes):
    flipped = codes.flip(-1)
    return torch.where(flipped < 4, 3 - flipped, flipped)


def augment(codes, rc=True):
    """exp01 augmentation on a GPU batch: reverse complement with p=0.5, then a shift in [-5, 5]
    with N padding. `rc=False` drops the reverse complement and keeps only the shift: strand-specific
    tasks (ECO promoters) must not see reverse-complemented training sequences."""
    if rc:
        flip = torch.rand(len(codes), device=codes.device) < 0.5
        codes = torch.where(flip[:, None], reverse_complement(codes), codes)
    shift = torch.randint(-5, 6, (len(codes), 1), device=codes.device)
    source = torch.arange(WINDOW, device=codes.device)[None] + shift
    valid = (source >= 0) & (source < WINDOW)
    shifted = codes.gather(1, source.clamp(0, WINDOW - 1))
    return torch.where(valid, shifted, torch.full_like(shifted, 4))


def one_hot(codes):
    return F.one_hot(codes.long(), 5)[..., :4].float()


def batches(codes, labels, batch_size, device, shuffle=False, generator=None):
    order = torch.randperm(len(codes), generator=generator) if shuffle else torch.arange(len(codes))
    for start in range(0, len(codes), batch_size):
        index = order[start : start + batch_size]
        yield codes[index].to(device, non_blocking=True), labels[index].to(device, non_blocking=True)


# ------------------------------------------------------------------------ model


class MultiKernelCNNStem(nn.Module):
    def __init__(self, in_channels=4, filters_per_kernel=72, kernels=(5, 7, 11, 15), stride=2, dropout=0.25):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv1d(in_channels, filters_per_kernel, k, stride=stride, padding=k // 2) for k in kernels]
        )
        # LayerNorm, not BatchNorm: no running statistics to drift between masked context batches
        # and the clean EMA target encoder.
        self.norm = nn.LayerNorm(filters_per_kernel * len(kernels))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        features = [F.gelu(conv(x)) for conv in self.convs]
        min_length = min(feature.shape[-1] for feature in features)
        x = torch.cat([feature[..., :min_length] for feature in features], dim=1).transpose(1, 2)
        return self.dropout(self.norm(x))


class ViralJEPAEncoder(nn.Module):
    """exp01 CNN-Transformer encoder with a CLS token prepended before the Transformer, as in
    Viraminer3. Tokens in `token_mask` (CLS excluded, never masked) are replaced by a learnable mask
    token after the stem. The caller must also set their bases to N before the stem, or the
    overlapping kernels of neighbouring tokens still see them."""

    def __init__(self, cnn_dropout=0.25, transformer_dropout=0.1, transformer_dim=288, filters_per_kernel=72,
                 kernels=(5, 7, 11, 15), cnn_stride=2, num_layers=6, nhead=8, max_len=WINDOW):
        super().__init__()
        self.transformer_dim = transformer_dim
        self.stem = MultiKernelCNNStem(4, filters_per_kernel, kernels, cnn_stride, cnn_dropout)
        stem_dim = filters_per_kernel * len(kernels)
        self.projection = nn.Identity() if stem_dim == transformer_dim else nn.Linear(stem_dim, transformer_dim)
        self.token_count = min(((max_len + 2 * (k // 2) - k) // cnn_stride) + 1 for k in kernels)
        self.cls_token = nn.Parameter(torch.randn(1, 1, transformer_dim) * 0.02)
        self.pos_enc = nn.Parameter(torch.randn(1, self.token_count + 1, transformer_dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, transformer_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(transformer_dim, nhead, transformer_dim * 4, transformer_dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(transformer_dim)

    def forward(self, x, token_mask=None, return_blocks=0):
        """(cls, tokens) after the final LayerNorm. With `return_blocks` = K, also the raw token
        outputs (CLS dropped) of the last K Transformer blocks, for data2vec-style targets."""
        x = self.projection(self.stem(x))
        if token_mask is not None:
            x = torch.where(token_mask[..., None], self.mask_token.to(x.dtype), x)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1).to(x.dtype), x], dim=1) + self.pos_enc
        blocks = []
        for layer in self.transformer.layers:
            x = layer(x)
            blocks.append(x[:, 1:])
        x = self.norm(x)
        if return_blocks:
            return x[:, 0], x[:, 1:], blocks[-return_blocks:]
        return x[:, 0], x[:, 1:]


def sinusoidal(count, dim):
    position = torch.arange(count)[:, None]
    frequency = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    table = torch.zeros(count, dim)
    table[:, 0::2] = torch.sin(position * frequency)
    table[:, 1::2] = torch.cos(position * frequency)
    return table[None]


def sinusoidal_scalar(values, dim):
    """Sinusoidal embedding of a continuous scalar, on the same frequency ladder as `sinusoidal`.
    Used for the genomic separation of the two views, so the conditioning adds no hyperparameter of
    its own (no bin count, no learned table)."""
    frequency = torch.exp(torch.arange(0, dim, 2, device=values.device, dtype=torch.float32)
                          * (-math.log(10000.0) / dim))
    angles = values.float().reshape(-1, 1) * frequency[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1).reshape(*values.shape, dim)


class JEPAPredictor(nn.Module):
    """JEPA-DNA predictor: 4 pre-norm layers at half the encoder width, 3 heads, frozen sinusoidal
    positions. Takes the context encoder's CLS and tokens; masked tokens are replaced by a learnable
    mask token, and every token's output is projected back to the encoder width (I-JEPA style
    per-token prediction)."""

    def __init__(self, dim=288, token_count=150, layers=4, heads=3, dropout=0.0):
        super().__init__()
        width = dim // 2
        self.embed = nn.Linear(dim, width)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        self.register_buffer("pos", sinusoidal(token_count + 1, width), persistent=False)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, dim)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, cls, tokens, token_mask):
        """Predicted representation of every token (the caller scores the masked ones)."""
        x = self.embed(torch.cat([cls[:, None], tokens], dim=1))
        mask = F.pad(token_mask, (1, 0))  # CLS is never masked
        x = torch.where(mask[..., None], self.mask_token.to(x.dtype), x)
        x = self.norm(self.transformer(x + self.pos))
        return self.out(x[:, 1:])


def mlp(*dims):
    """BYOL projector/predictor: Linear-LayerNorm-GELU blocks and a plain Linear output, so the
    output scale is free (LayerNorm in place of BYOL's BatchNorm, which would drift between the
    online and EMA copies)."""
    layers = []
    for width_in, width_out in zip(dims[:-2], dims[1:-1]):
        layers += [nn.Linear(width_in, width_out), nn.LayerNorm(width_out), nn.GELU()]
    return nn.Sequential(*layers, nn.Linear(dims[-2], dims[-1]))


class GlobalPredictor(nn.Module):
    """BYOL-style predictor of the other view's projected CLS, conditioned on how far apart the two
    views sit in their shared record.

    Why the conditioning: window B is drawn at random from the record, so an *unconditioned*
    predictor's loss-minimising output is the record's centroid, and the loss is floored at the
    within-record variance however good the encoder becomes. In corpus_v5 that floor is large --
    windows of one record agree only weakly (centred 4-mer cosine ~0.20 overall, ~0.01 on human
    chromosomes, where a random pair of windows is typically 100 Mbp apart) -- which is why the
    global term sits only ~10% below its batch-mean baseline while the token and k-mer terms reach
    16-19%. Telling the predictor the separation turns "predict a random window of this genome"
    into "predict a window this far away", which is answerable, and lets near and far pairs stop
    competing for the same output.

    The separation enters as sinusoidal features of log1p(|start_A - start_B|): a continuous
    encoding with no bin count or learned table, so nothing here needs tuning. The predictor is
    discarded after pretraining, exactly as before, so the encoder never reads a distance."""

    def __init__(self, dim, distance_dim=64):
        super().__init__()
        self.distance_dim = distance_dim
        self.net = mlp(dim + distance_dim, dim, dim)

    def forward(self, z, log_distance):
        features = sinusoidal_scalar(log_distance, self.distance_dim).to(z.dtype)
        return self.net(torch.cat([z, features], dim=-1))



class ViralJEPAClassifier(nn.Module):
    """Viraminer3 head: the encoder's CLS output (already LayerNorm'd), then an MLP."""

    def __init__(self, encoder, dropout=0.25, transformer_dim=288):
        super().__init__()
        self.encoder = encoder
        self.fc = nn.Sequential(
            nn.Linear(transformer_dim, 512), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(512),
            nn.Linear(512, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.fc(self.encoder(x)[0])


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def autocast(device):
    """bf16 on Ampere or newer; fp32 elsewhere (pre-Ampere GPUs only emulate bf16)."""
    enabled = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)
