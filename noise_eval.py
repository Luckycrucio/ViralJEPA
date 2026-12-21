"""Robustness of finished fullset fine-tunes to point mutations: score every
<run>/finetune/fullset_*/best_model.pt on the 15 noisy copies of fullset_test
(<noise-dir>/noise_{1,5,10}/seed_*/fullset_test.csv, from the Nanni et al. noise.rar).

Each (model, noisy set) gets the same outputs as a finetune.py run: result.json with "test" and
"test_rc" metrics (thresholds = best-F1 on fullset_validation, bootstrap 95% CIs) and
test_predictions.csv, under <run>/noise/<model>/noise_<rate>_seed_<s>/. Existing results are skipped.
The GPU predicts while a process pool computes the bootstrap metrics. At the end it writes
<run>/noise/summary.csv (one row per model x set) and <run>/noise/report.md (mean ± std per init and
noise rate, plus the 3-seed ensemble, with the clean fullset_test as the 0% row)."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from finetune import f1_threshold, metrics, predict, write_logits
from model import ViralJEPAClassifier, ViralJEPAEncoder, read_csv


def noise_sets(noise_dir):
    """[(rate, seed, path)] sorted by rate then seed."""
    found = []
    for path in noise_dir.glob("noise_*/seed_*/fullset_test.csv"):
        found.append((int(path.parent.parent.name.split("_")[1]), int(path.parent.name.split("_")[1]), path))
    return sorted(found)


def truncated_sets(tests):
    """Noisy copies whose row count is far below the rest.

    `SIM/noise_5/seed_5002/fullset_test.csv` ships truncated in the published archive -- about a
    tenth of the rows -- so every 5% mean would otherwise average four full copies with one tiny
    one. Detected by comparing each set against the median row count rather than against a
    hard-coded number, so a different archive is handled too."""
    counts = {key: len(labels) for key, (_, _, labels) in tests.items()}
    median = float(np.median(list(counts.values())))
    return {key for key, rows in counts.items() if rows < 0.5 * median}


def score(labels, plain, averaged, threshold_plain, threshold_rc):
    return {"test": metrics(labels, plain, threshold_plain), "test_rc": metrics(labels, averaged, threshold_rc)}


def main():
    args = parse_args()
    run, out_root = Path(args.run_dir), Path(args.run_dir) / "noise"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = noise_sets(Path(args.noise_dir))
    models = sorted(p.parent for p in (run / "finetune").glob("fullset_*/best_model.pt"))
    print(f"{len(models)} models x {len(sets)} noisy sets on {device}", flush=True)
    validation = read_csv(Path(args.data_path) / "fullset_validation.csv")
    tests = {(rate, seed): read_csv(path) for rate, seed, path in sets}
    truncated = truncated_sets(tests)
    for rate, seed in sorted(truncated):
        print(f"WARNING noise_{rate}/seed_{seed}: {len(tests[(rate, seed)][2]):,} rows, far below the other "
              f"copies. Scored and written, but excluded from the summary means and the ensemble.", flush=True)
    started = time.time()

    with ProcessPoolExecutor(args.workers) as pool:
        pending = []
        for model_dir in models:
            todo = [key for key in tests if not (out_root / model_dir.name / f"noise_{key[0]}_seed_{key[1]}" / "result.json").exists()]
            if not todo:
                print(f"{model_dir.name}: done already", flush=True)
                continue
            model = ViralJEPAClassifier(ViralJEPAEncoder()).to(device)
            model.load_state_dict(torch.load(model_dir / "best_model.pt", map_location=device))
            validation_plain, validation_averaged = predict(model, torch.from_numpy(validation[1]), device)
            thresholds = f1_threshold(validation[2], validation_plain), f1_threshold(validation[2], validation_averaged)
            for rate, seed in todo:
                ids, codes, labels = tests[(rate, seed)]
                plain, averaged, logit, logit_rc = predict(model, torch.from_numpy(codes), device, logits=True)
                out_dir = out_root / model_dir.name / f"noise_{rate}_seed_{seed}"
                out_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"id": ids, "label": labels, "probability": plain, "probability_rc": averaged}).to_csv(
                    out_dir / "test_predictions.csv", index=False)
                meta = {"task": "fullset_noise", "model": model_dir.name, "init": model_dir.name.split("_")[1],
                        "seed": int(model_dir.name.split("_s")[-1]), "noise_percent": rate, "noise_seed": seed,
                        "truncated": (rate, seed) in truncated}
                write_logits(run, model_dir.name, f"noise_{rate}_seed_{seed}", ids, labels,
                             (plain, averaged), (logit, logit_rc), meta)
                future = pool.submit(score, labels, plain, averaged, *thresholds)
                pending.append((model_dir.name, rate, seed, out_dir, future))
            print(f"{model_dir.name}: predicted {len(todo)} sets ({(time.time() - started) / 60:.1f} min)", flush=True)
            del model
        for name, rate, seed, out_dir, future in pending:
            init, model_seed = name.split("_")[1], int(name.split("_s")[-1])
            result = {"task": "fullset_noise", "model": name, "init": init, "seed": model_seed,
                      "noise_percent": rate, "noise_seed": seed, "truncated": (rate, seed) in truncated,
                      **future.result()}
            (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"metrics done ({(time.time() - started) / 60:.1f} min)", flush=True)
    summarise(run, out_root)


def summarise(run, out_root):
    rows = []
    for path in sorted(out_root.glob("fullset_*/noise_*/result.json")):
        r = json.loads(path.read_text())
        rows.append({"model": r["model"], "init": r["init"], "seed": r["seed"], "noise_percent": r["noise_percent"],
                     "noise_seed": r["noise_seed"], "truncated": bool(r.get("truncated", False)),
                     **{f"{k}": r["test"][k] for k in ("auroc", "ap", "f1", "precision", "recall", "mcc")},
                     **{f"{k}_rc": r["test_rc"][k] for k in ("auroc", "ap", "f1", "precision", "recall", "mcc")}})
    for path in sorted((run / "finetune").glob("fullset_*/result.json")):  # clean test = 0% noise
        r = json.loads(path.read_text())
        rows.append({"model": path.parent.name, "init": r["init"], "seed": r["seed"], "noise_percent": 0,
                     "noise_seed": 0, "truncated": False,
                     **{f"{k}": r["test"][k] for k in ("auroc", "ap", "f1", "precision", "recall", "mcc")},
                     **{f"{k}_rc": r["test_rc"][k] for k in ("auroc", "ap", "f1", "precision", "recall", "mcc")}})
    frame = pd.DataFrame(rows).sort_values(["init", "noise_percent", "seed", "noise_seed"])
    frame.to_csv(out_root / "summary.csv", index=False)
    # summary.csv keeps every row; the means and the ensemble below use only the full-size copies.
    dropped = sorted({(r, s) for r, s, t in zip(frame.noise_percent, frame.noise_seed, frame.truncated) if t})
    frame = frame[~frame["truncated"]]

    # 3-seed ensemble per (init, noisy set): mean of the RC-averaged probabilities.
    ensemble = []
    for init in sorted(frame["init"].unique()):
        sets = [(0, 0, run / "finetune" / "{}" / "test_predictions.csv")] + [
            (rate, seed, out_root / "{}" / f"noise_{rate}_seed_{seed}" / "test_predictions.csv")
            for rate, seed in sorted({(r, s) for r, s in zip(frame.noise_percent, frame.noise_seed) if r > 0})]
        names = sorted(frame.loc[frame["init"] == init, "model"].unique())
        for rate, seed, template in sets:
            paths = [Path(str(template).format(name)) for name in names]
            if not all(p.exists() for p in paths):
                continue
            predictions = [pd.read_csv(p) for p in paths]
            labels = predictions[0]["label"].to_numpy()
            probability = np.mean([p["probability_rc"].to_numpy() for p in predictions], axis=0)
            ensemble.append({"init": init, "noise_percent": rate, "noise_seed": seed,
                             "auroc_rc": roc_auc_score(labels, probability), "ap_rc": average_precision_score(labels, probability)})
    ensemble = pd.DataFrame(ensemble)
    ensemble.to_csv(out_root / "ensemble.csv", index=False)

    fmt = lambda v: f"{np.mean(v):.4f} ± {np.std(v):.4f}" if len(v) > 1 else f"{v.iloc[0]:.4f}"
    lines = [f"# {run.name}: fullset fine-tunes on noisy fullset_test", "",
             "Point-substitution noise from Nanni et al. (noise.rar), 5 noisy copies per rate. 0% is the clean test set.",
             "Per-model columns: mean ± std over the 3 training seeds × the noisy copies (RC-TTA). "
             "Ensemble: mean RC-averaged probability of the 3 seeds, mean ± std over the noisy copies.", "",
             "| init | noise | AUROC | AP | F1 | precision | recall | MCC | ensemble AUROC | ensemble AP |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    if dropped:
        lines[3:3] = [f"**Excluded as truncated in the published archive:** "
                      + ", ".join(f"noise_{r}/seed_{s}" for r, s in dropped)
                      + ". Those copies hold far fewer rows than the rest, so averaging them in would weight "
                        "one tenth-sized set equally with four full ones. They are scored and written to "
                        "summary.csv and logits/, but left out of the means and the ensemble above.", ""]
    for (init, rate), group in frame.groupby(["init", "noise_percent"]):
        e = ensemble[(ensemble["init"] == init) & (ensemble["noise_percent"] == rate)]
        lines.append(f"| {init} | {rate}% | " + " | ".join(fmt(group[f"{k}_rc"]) for k in ("auroc", "ap", "f1", "precision", "recall", "mcc"))
                     + f" | {fmt(e['auroc_rc']) if len(e) else '—'} | {fmt(e['ap_rc']) if len(e) else '—'} |")
    (out_root / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def parse_args():
    parser = argparse.ArgumentParser(description="Score fullset fine-tunes on the noisy fullset_test copies")
    parser.add_argument("--run-dir", required=True, help="e.g. exp06 (holds finetune/fullset_*/best_model.pt)")
    parser.add_argument("--data-path", required=True, help="folder with fullset_validation.csv")
    parser.add_argument("--noise-dir", required=True, help="folder with noise_{1,5,10}/seed_*/fullset_test.csv")
    parser.add_argument("--workers", type=int, default=4, help="processes for the bootstrap metrics")
    return parser.parse_args()


if __name__ == "__main__":
    main()
