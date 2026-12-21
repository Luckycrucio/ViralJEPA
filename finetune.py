"""exp04 supervised fine-tuning with the exp01 recipe (focal loss, AdamW, 120 epochs, patience 15)
and the Viraminer3 head: the MLP reads the encoder's own CLS output. As in Viraminer3, the
encoder's Transformer is frozen for the first 5 epochs (`--freeze-epochs`). Two tasks:
  fullset  train fullset_train, select on fullset_validation, test fullset_test
  anell    train training_data_anell (exact test duplicates removed, 10% stratified validation),
           test test_data_anell: anelloviruses are absent from both fine-tuning and corpus_v3
plus two out-of-domain tasks from OtherDatasets (balanced, three random train/val/test splits of one pool,
one folder per split seed: seed_1933, seed_1969, seed_2020; --seed picks the folder):
  eco      81 bp sequences (ECO_{train,val,test}.txt)
  enh      200 bp sequences (ENH_{train,val,test}.txt)
           shorter than the 300 bp window, so they are centred and N-padded to 300 bp
Model selection uses validation AP. Every evaluation reports plain and reverse-complement
averaged (RC-TTA) scores, with bootstrap 95% CIs on test.

Reverse complement is controlled by --rc (auto|on|off) and applies to both the training
augmentation and the test-time averaging. `auto`, the default, turns it off on eco: E. coli
promoters are strand-specific, so a reverse-complemented promoter is not a promoter, and both RC
as data augmentation and RC-TTA are invalid there. With RC off, "test_rc" repeats "test" and
result.json records "rc": false."""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef, precision_recall_curve, roc_auc_score

from model import CODE, WINDOW, ViralJEPAClassifier, ViralJEPAEncoder, augment, autocast, one_hot, parameter_count, read_csv, reverse_complement


def average_weights(states):
    """Mean of several epochs' weights (SWA). Only floating-point tensors are averaged; anything
    else (there are no buffers with running statistics in this model) is taken from the last."""
    averaged = {}
    for key, value in states[-1].items():
        if value.is_floating_point():
            averaged[key] = torch.stack([state[key].float() for state in states]).mean(0).to(value.dtype)
        else:
            averaged[key] = value.clone()
    return averaged


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, smoothing=0.05):
        super().__init__()
        self.alpha, self.gamma, self.smoothing = alpha, gamma, smoothing

    def forward(self, logits, targets):
        targets = targets[:, None] * (1 - self.smoothing) + 0.5 * self.smoothing
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return (self.alpha * (1 - torch.exp(-bce)) ** self.gamma * bce).mean()


def read_other(path, prefix):
    """(ids, uint8 codes (n, 300), labels) from an OtherDatasets file: TSV with a sequence/label
    header. Each sequence is centred in the window and padded with N on both sides, so its reverse
    complement stays (within one base) in the same positions."""
    frame = pd.read_csv(path, sep="\t")
    sequences = []
    for sequence in frame["sequence"].str.upper():
        sequence = sequence[:WINDOW]
        left = (WINDOW - len(sequence)) // 2
        sequences.append("N" * left + sequence + "N" * (WINDOW - len(sequence) - left))
    raw = np.frombuffer("".join(sequences).encode(), dtype=np.uint8).reshape(len(sequences), WINDOW)
    ids = np.array([f"{prefix}_{index}" for index in range(len(frame))])
    return ids, CODE[raw], frame["label"].to_numpy().astype(int)


def load_task(data, task, seed=0):
    """(train, validation, test) splits as (ids, codes, labels) tuples."""
    if task in ("eco", "enh"):
        folder = data / "OtherDatasets" / f"seed_{seed}"
        return tuple(read_other(folder / f"{task.upper()}_{name}.txt", f"{task}_s{seed}_{name}")
                     for name in ("train", "val", "test"))
    if task == "fullset":
        return tuple(read_csv(data / f"fullset_{name}.csv") for name in ("train", "validation", "test"))
    ids, codes, labels = read_csv(data / "training_data_anell_300_binary.csv")
    test = read_csv(data / "test_data_anell_300_binary.csv")
    test_sequences = {row.tobytes() for row in test[1]}
    keep = np.array([row.tobytes() not in test_sequences for row in codes])
    print(f"anell: dropped {int((~keep).sum())} training windows identical to a test window")
    ids, codes, labels = ids[keep], codes[keep], labels[keep]
    rng = np.random.default_rng(seed)
    validation = np.zeros(len(labels), dtype=bool)
    for label in (0, 1):
        members = np.flatnonzero(labels == label)
        validation[rng.choice(members, round(0.1 * len(members)), replace=False)] = True
    return (ids[~validation], codes[~validation], labels[~validation]), (ids[validation], codes[validation], labels[validation]), test


@torch.no_grad()
def predict(model, codes, device, batch_size=1024, rc=True, logits=False):
    """Plain and RC-averaged virus probabilities. With rc=False the reverse pass is skipped and the
    second array repeats the first, so every caller keeps working on strand-specific tasks.

    With logits=True the raw pre-sigmoid scores are returned as well, as
    (plain_prob, rc_prob, plain_logit, rc_logit). The probabilities are unchanged -- RC-TTA still
    averages the two *probabilities*, which is what every metric in this repo has always used --
    while rc_logit is the mean of the two raw logits. Logits are what downstream fusion needs:
    probabilities saturate at the tails, so averaging or recalibrating them across models throws
    away exactly the separation that the tails carry."""
    model.eval()
    plain, averaged, plain_logit, averaged_logit = [], [], [], []
    for start in range(0, len(codes), batch_size):
        batch = codes[start : start + batch_size].to(device)
        with autocast(device):
            forward = model(one_hot(batch)).float()
            reverse = model(one_hot(reverse_complement(batch))).float() if rc else forward
        plain.append(torch.sigmoid(forward).cpu())
        averaged.append(((torch.sigmoid(forward) + torch.sigmoid(reverse)) / 2).cpu() if rc
                        else torch.sigmoid(forward).cpu())
        plain_logit.append(forward.cpu())
        averaged_logit.append(((forward + reverse) / 2).cpu() if rc else forward.cpu())
    flat = lambda parts: torch.cat(parts).flatten().numpy()
    if logits:
        return flat(plain), flat(averaged), flat(plain_logit), flat(averaged_logit)
    return flat(plain), flat(averaged)


def write_logits(save_dir, name, split, ids, labels, probabilities, logit_values, meta):
    """One prediction file per (run, split) under <save-dir>/logits/, in a single schema for every
    task, init, seed and noise set, so files from different models column-join on `id`.

    `logit` / `logit_rc` are pre-sigmoid (rc = mean of the forward and reverse logits);
    `prob` / `prob_rc` are the probabilities the metrics in result.json are computed from
    (rc = mean of the two probabilities). Each run also drops a manifest shard; report.py merges
    the shards into logits/manifest.json, which avoids a read-modify-write race if runs are ever
    launched in parallel."""
    (plain_prob, rc_prob), (plain_logit, rc_logit) = probabilities, logit_values
    folder = Path(save_dir) / "logits"
    (folder / "manifest").mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_{split}.csv"
    frame = pd.DataFrame({"id": ids, "label": labels, "logit": plain_logit, "logit_rc": rc_logit,
                          "prob": plain_prob, "prob_rc": rc_prob})
    frame.to_csv(path, index=False)
    shard = folder / "manifest" / f"{name}_{split}.json"
    shard.write_text(json.dumps({"file": path.name, "split": split, "rows": len(frame),
                                 "positives": int(np.sum(labels)), **meta}, indent=2) + "\n")
    return path


def f1_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-8)
    return float(thresholds[int(np.argmax(f1))]) if len(thresholds) else 0.5


def bootstrap(labels, probabilities, samples=1000, seed=0):
    rng = np.random.default_rng(seed)
    auroc, ap = [], []
    for _ in range(samples):
        index = rng.integers(0, len(labels), len(labels))
        if labels[index].min() == labels[index].max():
            continue
        auroc.append(roc_auc_score(labels[index], probabilities[index]))
        ap.append(average_precision_score(labels[index], probabilities[index]))
    return {"auroc_ci95": np.percentile(auroc, [2.5, 97.5]).tolist(), "ap_ci95": np.percentile(ap, [2.5, 97.5]).tolist()}


def metrics(labels, probabilities, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, (probabilities >= threshold).astype(int), labels=[0, 1]).ravel()
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "ap": float(average_precision_score(labels, probabilities)),
        "threshold": threshold,
        "precision": float(tp / max(1, tp + fp)),
        "recall": float(tp / max(1, tp + fn)),
        "f1": float(2 * tp / max(1, 2 * tp + fp + fn)),
        "specificity": float(tn / max(1, tn + fp)),
        "accuracy": float((tp + tn) / max(1, tp + tn + fp + fn)),
        "mcc": float(matthews_corrcoef(labels, (probabilities >= threshold).astype(int))),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        **bootstrap(labels, probabilities),
    }


def main():
    args = parse_args()
    out_dir = Path(args.save_dir) / "finetune" / f"{args.task}_{args.init}_s{args.seed}"
    if (out_dir / "result.json").exists():
        print("Already done:", out_dir)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # ECO promoters are strand-specific: no reverse complement, as training augmentation or at test.
    use_rc = {"auto": args.task != "eco", "on": True, "off": False}[args.rc]
    print(f"reverse complement: {'on' if use_rc else 'off'} (--rc {args.rc})")

    # anell keeps its exp04 validation split (seed 0) for every training seed; eco/enh read split args.seed.
    train, validation, test = load_task(Path(args.data_path), args.task, args.seed if args.task in ("eco", "enh") else 0)
    train_codes, train_labels = torch.from_numpy(train[1]), torch.from_numpy(train[2]).float()
    validation_codes, test_codes = torch.from_numpy(validation[1]), torch.from_numpy(test[1])
    print(f"{args.task}: train {len(train_labels):,} ({int(train_labels.sum())} viral) | "
          f"validation {len(validation[2]):,} ({int(validation[2].sum())}) | test {len(test[2]):,} ({int(test[2].sum())})")

    encoder = ViralJEPAEncoder()
    if args.init == "jepa":
        encoder.load_state_dict(torch.load(args.encoder, map_location="cpu")["target_encoder"])
    model = ViralJEPAClassifier(encoder).to(device)

    # The encoder's Transformer gets the lower rate; the stem, CLS token, positions and the freshly
    # initialised MLP get the higher one (as in Viraminer3).
    transformer = [p for n, p in model.named_parameters() if n.startswith("encoder.transformer.")]
    other = [p for n, p in model.named_parameters() if not n.startswith("encoder.transformer.")]
    optimizer = torch.optim.AdamW(
        [{"params": other, "lr": args.lr}, {"params": transformer, "lr": args.transformer_lr}],
        weight_decay=args.weight_decay,
    )
    schedule = lambda epoch: (epoch + 1) / args.warmup_epochs if epoch < args.warmup_epochs else 0.5 * (
        1 + np.cos(np.pi * (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    criterion = FocalLoss()

    # As in Viraminer3, the encoder's Transformer is frozen for the first `freeze_epochs` epochs: only
    # the stem, CLS token, positions and the new MLP train. For a pretrained encoder this is LP-FT
    # (fit the head before the features move). Frozen parameters get no gradient, so AdamW skips
    # them, weight decay included.
    # Checkpoint selection is smoothed and averaged, because the raw argmax of a flat validation
    # curve is a free source of seed-to-seed variance: in exp07 the pretrained arm stopped at
    # epochs 27/58/48 on anell while the random arm sat at 94-113, and the spread of the pretrained
    # arm was four times the random one. `--selection-window` scores each epoch by the trailing
    # mean of validation AP instead of its own value, and `--swa-epochs` saves the average of the
    # last few epochs' weights rather than one epoch's. Both are fixed constants, not tuned.
    best_ap, best_epoch, history, started = -1.0, 0, [], time.time()
    recent_weights, smoothed_ap = deque(maxlen=max(1, args.swa_epochs)), deque(maxlen=max(1, args.selection_window))
    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.freeze_epochs
        model.encoder.transformer.requires_grad_(not frozen)
        model.train()
        total, count = 0.0, 0
        order = torch.randperm(len(train_codes), generator=generator)
        for start in range(0, len(order), args.batch_size):
            index = order[start : start + args.batch_size]
            codes, labels = augment(train_codes[index].to(device), rc=use_rc), train_labels[index].to(device)
            with autocast(device):
                loss = criterion(model(one_hot(codes)).float(), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total, count = total + loss.item() * len(index), count + len(index)
        scheduler.step()

        plain, averaged = predict(model, validation_codes, device, rc=use_rc)
        row = {
            "epoch": epoch, "train_loss": total / count,
            "val_auroc": roc_auc_score(validation[2], plain), "val_ap": average_precision_score(validation[2], plain),
            "val_auroc_rc": roc_auc_score(validation[2], averaged), "val_ap_rc": average_precision_score(validation[2], averaged),
            "lr": optimizer.param_groups[0]["lr"], "transformer_frozen": frozen, "minutes": (time.time() - started) / 60,
        }
        # Collect weights for averaging only once the Transformer is training: across the freeze
        # boundary the model moves too far for an average of the two sides to mean anything.
        if epoch > args.freeze_epochs:
            recent_weights.append({k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
        smoothed_ap.append(row["val_ap_rc"])
        row["val_ap_rc_smoothed"] = float(np.mean(smoothed_ap))
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        if row["val_ap_rc_smoothed"] > best_ap:
            best_ap, best_epoch = row["val_ap_rc_smoothed"], epoch
            torch.save(average_weights(recent_weights) if recent_weights else model.state_dict(),
                       out_dir / "best_model.pt")
        print(f"epoch {epoch:3d} | loss {row['train_loss']:.4f} | val AUROC {row['val_auroc_rc']:.4f} "
              f"AP {row['val_ap_rc']:.4f} (smoothed {row['val_ap_rc_smoothed']:.4f}, "
              f"{'RC-TTA' if use_rc else 'plain'}) | best {best_ap:.4f} @ {best_epoch}", flush=True)
        if epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    validation_plain, validation_averaged, validation_logit, validation_logit_rc = predict(
        model, validation_codes, device, rc=use_rc, logits=True)
    test_plain, test_averaged, test_logit, test_logit_rc = predict(model, test_codes, device, rc=use_rc, logits=True)
    name = f"{args.task}_{args.init}_s{args.seed}"
    result = {
        "task": args.task, "init": args.init, "seed": args.seed, "rc": use_rc,
        "encoder": args.encoder if args.init == "jepa" else None,
        "parameters": parameter_count(model),
        "best_epoch": best_epoch, "epochs_run": len(history), "minutes": (time.time() - started) / 60,
        # The selected model is an average of the last epochs' weights, so its own validation AP is
        # not the smoothed score that selected it: both are recorded.
        "selection_ap_rc_smoothed": best_ap,
        "selection_window": args.selection_window, "swa_epochs": args.swa_epochs,
        "validation_ap_rc": float(average_precision_score(validation[2], validation_averaged)),
        "test": metrics(test[2], test_plain, f1_threshold(validation[2], validation_plain)),
        "test_rc": metrics(test[2], test_averaged, f1_threshold(validation[2], validation_averaged)),
    }
    meta = {"task": args.task, "init": args.init, "seed": args.seed, "rc": use_rc,
            "encoder": args.encoder if args.init == "jepa" else None, "model": name}
    write_logits(args.save_dir, name, "validation", validation[0], validation[2],
                 (validation_plain, validation_averaged), (validation_logit, validation_logit_rc), meta)
    write_logits(args.save_dir, name, "test", test[0], test[2],
                 (test_plain, test_averaged), (test_logit, test_logit_rc), meta)
    # Kept for the existing readers (report.py, noise_eval.py ensemble).
    pd.DataFrame({"id": test[0], "label": test[2], "probability": test_plain, "probability_rc": test_averaged}).to_csv(
        out_dir / "test_predictions.csv", index=False)
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="exp04 fine-tuning on ViraMiner")
    parser.add_argument("--task", choices=["fullset", "anell", "eco", "enh"], required=True)
    parser.add_argument("--init", choices=["jepa", "random"], required=True)
    parser.add_argument("--encoder", help="pretrain/encoder.pt (for --init jepa)")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--seed", type=int, default=0,
                        help="training seed; for eco/enh also the OtherDatasets split (1933, 1969 or 2020)")
    parser.add_argument("--rc", choices=["auto", "on", "off"], default="auto",
                        help="reverse complement as training augmentation and test-time averaging "
                             "(auto: off on eco, on elsewhere)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--freeze-epochs", type=int, default=5,
                        help="epochs at the start with the encoder's Transformer frozen (Viraminer3: 5; 0 disables)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--transformer-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--selection-window", type=int, default=3,
                        help="epochs in the trailing mean of validation AP used to pick the checkpoint (1 = argmax)")
    parser.add_argument("--swa-epochs", type=int, default=5,
                        help="epochs whose weights are averaged into the saved checkpoint (1 = no averaging)")
    return parser.parse_args()


if __name__ == "__main__":
    main()
