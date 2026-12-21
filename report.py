"""Collect the results of an exp04-style run (exp04, exp05, exp06, exp07) into report.md
(mean ± std over seeds) and report.png.

Pretraining is read from every <run>/pretrain_s<seed> folder (exp07 runs three seeds), falling back
to the single <run>/pretrain of the earlier runs. Fine-tuning rows record whether reverse complement
was used; rows without it (eco) leave the RC-TTA columns empty instead of repeating the plain ones."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# exp01 (token-level JEPA on fullset_train only), single seed, fullset_test.
EXP01 = {"auroc": 0.9145, "ap": 0.4639, "auroc_rc": 0.9224, "ap_rc": 0.508}


def mean_std(values, digits=4):
    values = [v for v in values if not (isinstance(v, float) and np.isnan(v))]
    if not values:
        return "—"
    return (f"{np.mean(values):.{digits}f} ± {np.std(values):.{digits}f}" if len(values) > 1
            else f"{values[0]:.{digits}f}")


def number(value, digits=4):
    """A table cell; an em dash where a measurement had no pairs to average."""
    return "—" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-dir", required=True)
    root = Path(parser.parse_args().save_dir)
    lines = [f"# {root.name} report", ""]

    runs = sorted((d for d in root.glob("pretrain_s*") if (d / "probe_test.json").exists()),
                  key=lambda d: int(d.name.split("_s")[-1]))
    if not runs and (root / "pretrain" / "probe_test.json").exists():
        runs = [root / "pretrain"]
    if runs:
        lines += ["## Pretraining", ""]
        for run in runs:
            seed = run.name.split("_s")[-1] if "_s" in run.name else "0"
            gate = json.loads((run / "probe_test.json").read_text())
            history = pd.read_csv(run / "history.csv").iloc[-1]
            lines += [
                f"**seed {seed}** ({run.name}): {gate['steps']:,} steps, {gate['pretrain_hours']:.1f} h, "
                "last window (batch-mean baselines in brackets): "
                f"jepa {history['jepa']:.4f} ({history['jepa_constant']:.4f}), "
                f"global {history['global']:.4f} ({history['global_constant']:.4f}), "
                f"kmer {history['kmer']:.4f} ({history['kmer_constant']:.4f}), "
                f"mlm {history['mlm']:.3f} (acc {history['mlm_accuracy']:.3f}), var {history['variance']:.3f}, "
                f"cov {history['covariance']:.4f}, CLS std {history['cls_std']:.3f}, "
                f"token similarity {history['token_similarity']:.3f}, mask {history['mask_ratio']:.2f}.",
                "",
            ]
        lines += [
            "Frozen linear probe (train fullset_train, score fullset_test, RC-averaged features):",
            "",
            "| seed | encoder | features | AUROC | AP | RankMe |",
            "|---|---|---|---|---|---|",
        ]
        probes = []
        for run in runs:
            seed = run.name.split("_s")[-1] if "_s" in run.name else "0"
            gate = json.loads((run / "probe_test.json").read_text())
            for name, probe in (("random init", gate["random_init"]), ("JEPA (EMA target)", gate["jepa_target_encoder"])):
                for features, prefix in (("CLS", ""), ("mean-pool", "mean_")):
                    probes.append({"seed": seed, "encoder": name, "features": features,
                                   "auroc": probe[prefix + "probe_auroc"], "ap": probe[prefix + "probe_ap"],
                                   "rankme": probe[prefix + "rankme"]})
                    lines.append(f"| {seed} | {name} | {features} | {probes[-1]['auroc']:.4f} | "
                                 f"{probes[-1]['ap']:.4f} | {probes[-1]['rankme']:.1f} |")
        lines.append("")
        if len(runs) > 1:
            frame = pd.DataFrame(probes)
            lines += [f"Across the {len(runs)} pretraining seeds, mean ± std:", "",
                      "| encoder | features | AUROC | AP | RankMe |", "|---|---|---|---|---|"]
            for (name, features), group in frame.groupby(["encoder", "features"], sort=False):
                lines.append(f"| {name} | {features} | {mean_std(list(group['auroc']))} | "
                             f"{mean_std(list(group['ap']))} | {mean_std(list(group['rankme']), 1)} |")
            lines.append("")

        gcs_runs = [r for r in runs if "gcs_jepa_target_encoder" in json.loads((r / "probe_test.json").read_text())]
        if gcs_runs:
            lines += [
                "### Genome consistency (held-out records, RC-averaged CLS features)",
                "",
                "AUC = P(two windows of one record score above two windows of different records of the same "
                "category); alignment = the same contrast as a cosine difference. Pairs are at least 300 bp apart, "
                "so no pair shares sequence. The records are held out of pretraining, and the 4-mer row is the same "
                "measure on raw composition -- the floor a learned representation has to beat.",
                "",
                "| seed | encoder | AUC | AUC < 1 kb | AUC > 10 kb | alignment | retrieval@1 | uniformity |",
                "|---|---|---|---|---|---|---|---|",
            ]
            collected = []
            for run in gcs_runs:
                seed = run.name.split("_s")[-1] if "_s" in run.name else "0"
                gate = json.loads((run / "probe_test.json").read_text())
                for name, key in (("random init", "gcs_random_init"), ("4-mer profile", "gcs_kmer_profile"),
                                  ("JEPA (EMA target)", "gcs_jepa_target_encoder")):
                    g = gate.get(key)
                    if not g:
                        continue
                    collected.append({"encoder": name, **{k: g[k] for k in
                                      ("gcs_auc", "gcs_auc_near", "gcs_auc_far", "gcs_align", "gcs_retrieval1",
                                       "uniformity")}})
                    lines.append(f"| {seed} | {name} | " + " | ".join(
                        number(g[k]) for k in ("gcs_auc", "gcs_auc_near", "gcs_auc_far", "gcs_align",
                                               "gcs_retrieval1", "uniformity")) + " |")
            lines.append("")
            if len(gcs_runs) > 1:
                frame = pd.DataFrame(collected)
                lines += [f"Across the {len(gcs_runs)} pretraining seeds, mean ± std:", "",
                          "| encoder | AUC | AUC < 1 kb | AUC > 10 kb | alignment | retrieval@1 |",
                          "|---|---|---|---|---|---|"]
                for name, group in frame.groupby("encoder", sort=False):
                    lines.append(f"| {name} | " + " | ".join(mean_std(list(group[k])) for k in
                                 ("gcs_auc", "gcs_auc_near", "gcs_auc_far", "gcs_align", "gcs_retrieval1")) + " |")
                lines.append("")
            # Per category, JEPA only: which categories the encoder actually made consistent.
            first = json.loads((gcs_runs[0] / "probe_test.json").read_text())["gcs_jepa_target_encoder"]
            categories = sorted(k[len("gcs_auc_"):] for k in first
                                if k.startswith("gcs_auc_") and k[len("gcs_auc_"):] not in ("near", "far"))
            if categories:
                lines += ["Per category (JEPA encoder, mean ± std over seeds), with the 4-mer floor beside it:", "",
                          "| category | JEPA AUC | 4-mer AUC | JEPA alignment |", "|---|---|---|---|"]
                gates = [json.loads((r / "probe_test.json").read_text()) for r in gcs_runs]
                for name in categories:
                    jepa = [g["gcs_jepa_target_encoder"][f"gcs_auc_{name}"] for g in gates]
                    kmer = [g["gcs_kmer_profile"][f"gcs_auc_{name}"] for g in gates if "gcs_kmer_profile" in g]
                    align = [g["gcs_jepa_target_encoder"][f"gcs_align_{name}"] for g in gates]
                    lines.append(f"| {name} | {mean_std(jepa)} | {mean_std(kmer) if kmer else '—'} | "
                                 f"{mean_std(align)} |")
                lines.append("")

    rows = [json.loads(path.read_text()) for path in sorted((root / "finetune").glob("*/result.json"))]
    if rows:
        lines += [
            "## Fine-tuning (test set, mean ± std over seeds)",
            "",
            "| task | init | seeds | AUROC | AP | AUROC RC-TTA | AP RC-TTA | AP 95% CI (first seed) | F1 | precision | recall |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        if any(r["task"] == "fullset" for r in rows):
            lines.append(f"| fullset | exp01 | 1 | {EXP01['auroc']:.4f} | {EXP01['ap']:.4f} | {EXP01['auroc_rc']:.4f} | {EXP01['ap_rc']:.4f} | | | | |")
        for (task, init), group in pd.DataFrame(rows).groupby(["task", "init"]):
            group = group.sort_values("seed")
            plain, rc = list(group["test"]), list(group["test_rc"])
            # Runs made before --rc existed were all RC; eco runs after it are not.
            used_rc = all(row.get("rc", True) for row in group.to_dict("records"))
            best = rc if used_rc else plain
            ci = best[0]["ap_ci95"]
            lines.append(
                f"| {task} | {init} | {len(group)} | {mean_std([m['auroc'] for m in plain])} | {mean_std([m['ap'] for m in plain])} | "
                + (f"{mean_std([m['auroc'] for m in rc])} | {mean_std([m['ap'] for m in rc])} | " if used_rc else "— | — | ")
                + f"[{ci[0]:.3f}, {ci[1]:.3f}] | "
                f"{mean_std([m['f1'] for m in best])} | {mean_std([m['precision'] for m in best])} | {mean_std([m['recall'] for m in best])} |"
            )
        lines += ["", "fullset = fullset_test (551 viral / 26,405). anell = test_data_anell (1,348 viral / 27,644), "
                  "anelloviruses unseen in pretraining and fine-tuning. eco / enh = OtherDatasets ECO (81 bp, 461 positive / 927) "
                  "and ENH (200 bp, 200 / 400), centred and N-padded to 300 bp; their seeds are the three dataset splits "
                  "(1933, 1969, 2020), so the std includes split variance. Threshold = best F1 on validation. "
                  "eco is strand-specific (promoters): it is trained and scored without reverse complement, so its "
                  "RC-TTA columns are empty and its F1 / precision / recall are the plain ones.", ""]

        other = [r for r in rows if r["task"] in ("eco", "enh")]
        if other:
            lines += [
                "### OtherDatasets (test set, mean ± std over the three splits)",
                "",
                "| task | init | splits | accuracy | MCC | F1 | AUROC | AP |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for (task, init), group in pd.DataFrame(other).groupby(["task", "init"]):
                group = group.sort_values("seed")
                used_rc = all(row.get("rc", True) for row in group.to_dict("records"))
                scored = list(group["test_rc"] if used_rc else group["test"])
                lines.append(f"| {task} | {init} | {len(group)} | " + " | ".join(
                    mean_std([m[key] for m in scored]) for key in ("accuracy", "mcc", "f1", "auroc", "ap")) + " |")
            lines += ["", "Accuracy, MCC and F1 at the best-F1 threshold on validation. RC-TTA on enh, plain on eco "
                      "(strand-specific).", ""]

        tasks = [t for t in ("fullset", "anell", "eco", "enh") if any(r["task"] == t for r in rows)]
        fig, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 4.5), squeeze=False)
        for axis, task in zip(axes[0], tasks):
            for path in sorted((root / "finetune").glob(f"{task}_*/history.csv")):
                history = pd.read_csv(path)
                axis.plot(history["epoch"], history["val_ap_rc"], label=path.parent.name,
                          ls="-" if "_jepa_" in path.parent.name else "--")
            task_rc = all(r.get("rc", True) for r in rows if r["task"] == task)
            axis.set(title=f"{task}: validation AP ({'RC-TTA' if task_rc else 'plain'})", xlabel="epoch")
            axis.grid(alpha=0.3)
            axis.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(root / "report.png", dpi=150)
        plt.close(fig)

    # Merge the per-run manifest shards into one index of the saved logits.
    shards = sorted((root / "logits" / "manifest").glob("*.json"))
    if shards:
        entries = [json.loads(p.read_text()) for p in shards]
        (root / "logits" / "manifest.json").write_text(json.dumps(
            {"run": root.name,
             "schema": {"id": "row id, stable across runs", "label": "0/1 truth",
                        "logit": "pre-sigmoid score, plain (single forward pass)",
                        "logit_rc": "mean of the forward and reverse-complement logits",
                        "prob": "sigmoid(logit); what the plain metrics use",
                        "prob_rc": "mean of the forward and reverse-complement probabilities; "
                                   "what the RC-TTA metrics use"},
             "files": entries}, indent=2) + "\n")
        print(f"logits: {len(entries)} files indexed in {root / 'logits' / 'manifest.json'}")

    (root / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
