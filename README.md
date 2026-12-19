# ViralJEPA — self-supervised pretraining as a training-signal axis

A CNN-Transformer encoder (**ConvCLS**) is pretrained without labels on 300 bp DNA windows with a
Joint-Embedding Predictive Architecture and same-genome supervision on a CLS token, then fine-tuned
for binary DNA classification. The pretraining corpus is built in
[Luckycrucio/CorpusViralJEPA](https://github.com/Luckycrucio/CorpusViralJEPA).

## What this contributes to the article

The merged paper (Simion, Nanni & Fusaro, *Leveraging Architectural Diversity for DNA Sequence
Classification*) argues that performance on raw DNA is governed by three independent axes. This work
fills the third one. The same model therefore enters the paper as **two separate objects**:

| Object | Where it goes | Claim |
|---|---|---|
| **ConvCLS**, supervised, random init | Axis A, a sixth architecture in the grid | none — it is deliberately mid-pack |
| **ConvCLS + ViralJEPA** | Axis C, the training-signal axis | the *signal* helps, architecture held fixed |

Placing the pretrained model in the architecture grid would claim "better architecture", which is
untestable here since no other architecture in the grid is pretrained. Keeping it in Axis C, with its
own random-init control printed directly above it, is what makes the comparison honest — and the
architecture being ordinary in Axis A is load-bearing, not a weakness.

**The result is a dissociation.** Hold the architecture fixed and change only the training signal
(exp06, plain single-pass, AUROC ×100):

| Benchmark | ConvCLS random | + ViralJEPA | article best single |
|---|---|---|---|
| OOD / anell (unseen family) | 79.08 | **89.51** | 85.03 (DB2-C1) |
| VM / fullset | 91.81 | 93.41 | 94.77 (FE-C1) |
| ENH | 85.07 | 85.01 | 84.05 (GE-C3) |

Pretraining pays where the test distribution moves away from training — an unseen viral family — and
does nothing on in-distribution regulatory tasks. That dissociation is the finding; a uniform gain
would have been a weaker result.

Cross-paper comparisons must be **plain vs plain**: the article's numbers are single-pass, so RC-TTA
columns are reported separately and never compared against it. Planning and open items live in
`claude/merge-plan-second-axis.md`.

## Method

JEPA does not reconstruct masked DNA. It predicts the *representation* an EMA copy of the encoder
assigns to hidden regions while that copy sees the full sequence. Two levels are trained at once:

- **Tokens** (1 per 2 bp): hidden tokens are predicted from visible ones (token JEPA, data2vec
  targets = mean of the last 3 blocks); scattered single tokens are decoded back to bases (MLM).
- **The CLS token**, which the classifier reads: from a masked window A it predicts the EMA encoder's
  CLS embedding of **another window B of the same genome, contig or chromosome**, plus B's 4-mer
  profile. No label is used — only which windows share a record.

```
L = L_jepa + L_global + L_kmer + L_mlm + L_var(z; γ=1) + 0.04 · L_cov(z)
```

One pretraining step, as implemented (the classifier is not part of it: fine-tuning keeps only the
EMA target encoder and puts an MLP on its CLS output):

```mermaid
flowchart TD
    subgraph Views["Two views per step"]
        A["Window A, 300 bp<br/>RC + ±5 bp shift"]
        B["Window B, 300 bp<br/>another window of the same record<br/>own RC + shift"]
    end

    A --> MK["Span mask + scattered MLM tokens<br/>hidden bases set to N"]
    MK --> OH["One-hot [batch, 300, 4]"]
    OH --> STEM["CNN stem: Conv1D k = 5 / 7 / 11 / 15<br/>72 filters each, stride 2, GELU<br/>concat → LayerNorm → 150 tokens × 288"]
    STEM --> MT["Hidden tokens → learnable mask token<br/>prepend CLS, + learned positions (151)"]
    MT --> ENC["Context encoder<br/>6-layer pre-norm Transformer, 8 heads<br/>→ final LayerNorm"]
    ENC --> CCLS["CLS"]
    ENC --> CTOK["150 tokens"]

    CCLS --> PRED["Predictor<br/>Linear 288→144, hidden → mask token<br/>sinusoidal positions, 4 layers, 3 heads<br/>→ Linear 144→288 per token"]
    CTOK --> PRED
    CTOK --> MLMH["MLM head<br/>Linear 288→8 (2 bases per token)"]
    CCLS --> PROJ["Projector<br/>288→1024→1024"]
    CCLS --> KH["4-mer head<br/>Linear 288→256"]
    PROJ --> GP["Global predictor<br/>1024→1024→1024"]

    A --> TEA["Target encoder (EMA), full window A"]
    TEA --> TT["Mean of the last 3 blocks' tokens<br/>each LayerNorm'd, no affine"]
    B --> TEB["Target encoder (EMA), clean window B"]
    TEB --> TPROJ["Target projector (EMA)<br/>on B's CLS"]
    B --> KP["4-mer profile of B<br/>both strands"]

    PRED --> LJ["L_jepa: MSE on every<br/>JEPA span token"]
    TT --> LJ
    MLMH --> LM["L_mlm: cross-entropy on the<br/>bases of the scattered MLM tokens"]
    GP --> LG["L_global: 1 − cos"]
    TPROJ --> LG
    PROJ --> LV["L_var (γ = 1) + 0.04 · L_cov<br/>on the projector output"]
    KH --> LK["L_kmer: KL"]
    KP --> LK
```

The EMA copy covers both the encoder and the projector (`m` rising 0.996 → 1.0). The predictor,
global predictor, MLM head and 4-mer head have no EMA copy and are discarded after pretraining.


VICReg's variance and covariance terms act on the projector output `z`, not on the representation:
exp03 put them on the pooled tokens and collapsed them. Masking covers ~28% of tokens at the start
and ~36% at the end; hidden bases are set to N *before* the stem, so no visible token's convolution
sees them.

| Part | Shape | Params |
|---|---|---|
| Encoder | CNN stem (kernels 5/7/11/15, 72 filters, stride 2) → 150 tokens × 288 → CLS + learned positions → 6-layer pre-norm Transformer (8 heads) | 6.05M |
| Token predictor | 288→144, 4 layers, 3 heads, → 288 per token | 1.09M |
| Projector / global predictor | 288→1024→1024 / 1024→1024→1024 on the CLS | 3.45M |
| Classifier | CLS → MLP 288→512→128→1, focal loss (α 0.75, γ 2) | 6.27M total |

Pretraining: 60k steps × batch 512, AdamW 5e-4 → 1e-6, 3k warmup, bf16, ~2.1 h on one GPU.
Fine-tuning: ≤120 epochs, patience 15, LP-FT (Transformer frozen 5 epochs), lr 1e-4 / 5e-5.
Full derivations and figures are in `ViralJEPA_report/ViralJEPA_report.tex`.

## Benchmarks

| Task | Data | Test |
|---|---|---|
| `fullset` (VM) | ViraMiner, ~2% viral | `fullset_test`, 551 viral / 26,405 |
| `anell` (OOD) | anelloviruses absent from pretraining *and* fine-tuning | `test_data_anell`, 1,348 / 27,644 |
| SIM | `fullset_test` with 1 / 5 / 10% substitutions, 5 copies each | scored by `noise_eval.py` |
| `eco` (ECO) | *E. coli* promoters, 81 bp | 927 (461 + / 466 −) |
| `enh` (ENH) | human enhancers, 200 bp | 400 (200 / 200) |

ECO and ENH come from the article's **leakage-free resplits** (`datasets_leakfree/` in the article
repo, verified byte-identical to `dataset/OtherDatasets/`): training and test were pooled, blastn
clustered similar sequences (≥80% identity over ≥80% of the shorter), and whole clusters were
assigned to test, so no test sequence has a training hit. One folder per seed — 1933, 1969, 2020 —
and `--seed` picks the folder, so the spread includes split variance. ECO is **not** balanced
(train 2,272+/1,926−). Sequences are centred and N-padded to the 300 bp window.

**ECO is strand-specific.** A reverse-complemented promoter is not a promoter, so RC is invalid both
as training augmentation and as test-time averaging. `finetune.py --rc auto` (the default) resolves
to off on `eco`, on elsewhere; `result.json` records `"rc"`.

**Known data defect:** `SIM/noise_5/seed_5002/fullset_test.csv` is truncated in the published archive
— 2,533 rows (54 positives) instead of 26,404 (551). Every 5% SIM mean therefore averages four full
copies and one tenth-sized one. 1% and 10% are unaffected.

## Experiments

Frozen linear probe on `fullset_test` and fine-tuned test AP (RC-TTA, mean ± std over 3 seeds):

| | probe AUROC | probe AP | RankMe | fullset AP, JEPA | fullset AP, random | anell AP, JEPA | anell AP, random |
|---|---|---|---|---|---|---|---|
| exp02 | 0.609 (rand 0.833) | 0.031 (0.111) | 20.6 | 0.200 ± 0.032 | 0.609 ± 0.001 | 0.098 ± 0.002 | 0.255 ± 0.020 |
| exp03 | 0.624 (rand 0.839) | 0.035 (0.130) | 285.2 | 0.592 ± 0.007 | 0.607 ± 0.003 | 0.250 ± 0.039 | 0.271 ± 0.021 |
| exp04 | 0.912 (rand 0.840) | 0.375 (0.135) | 158.8 | 0.625 ± 0.011 | 0.617 ± 0.005 | 0.491 ± 0.030 | 0.268 ± 0.006 |
| exp05 | 0.919 | 0.387 | — | 0.626 | 0.617 | 0.508 | 0.268 |
| **exp06** | **0.909** | **0.355** | 159.4 | **0.635 ± 0.004** | 0.617 ± 0.005 | **0.517 ± 0.008** | 0.268 ± 0.006 |

- **exp02** pooled the JEPA target over the whole sequence and put VICReg on the predictor, whose
  final LayerNorm satisfied the variance term while the encoder collapsed (RankMe ~20).
- **exp03** moved VICReg onto the encoder's mean-pooled output; a mean of 150 LayerNorm'd tokens can
  only vary across the batch if the tokens align, so they collapsed onto one vector per sequence
  (token similarity 0.97) and the probe ended *below* a random encoder.
- **exp04** is the current design: CLS inside the encoder, sequence-level objectives against a
  same-record window B, free tokens, LP-FT. First run whose frozen features beat random init.
- **exp05** reran exp04 on `corpus_v4` (BLASTn decontamination, 167k windows dropped, mostly human
  repeats). Decontamination cost nothing and changed no conclusion.

### exp06 — `corpus_v5`, plus ECO and ENH

Same code, config and seeds as exp04, on `corpus_v5` (stricter BLASTn rule, see
[corpus/README.md](../corpus/README.md)), with `eco` and `enh` added: 24 fine-tunes in total.

| task | init | AUROC | AP | AUROC RC-TTA | AP RC-TTA |
|---|---|---|---|---|---|
| fullset | jepa | 0.9341 ± 0.0051 | 0.6094 ± 0.0096 | 0.9417 ± 0.0059 | 0.6347 ± 0.0041 |
| fullset | random | 0.9181 ± 0.0048 | 0.5732 ± 0.0047 | 0.9314 ± 0.0033 | 0.6167 ± 0.0051 |
| anell | jepa | 0.8951 ± 0.0061 | 0.4724 ± 0.0131 | 0.9144 ± 0.0039 | 0.5166 ± 0.0080 |
| anell | random | 0.7908 ± 0.0032 | 0.2307 ± 0.0094 | 0.8216 ± 0.0069 | 0.2684 ± 0.0064 |
| enh | jepa | 0.8501 ± 0.0134 | 0.8630 ± 0.0167 | 0.8553 ± 0.0122 | 0.8675 ± 0.0127 |
| enh | random | 0.8507 ± 0.0046 | 0.8596 ± 0.0048 | 0.8524 ± 0.0084 | 0.8624 ± 0.0064 |

On SIM (`noise_eval.py`), both arms degrade gracefully; under RC-TTA the **random** ensemble is ahead
at 10% (AP 0.460 vs 0.403), a TTA-headroom effect rather than degradation — report both columns.

**The exp06 `eco` rows do not stand:** they used RC as augmentation and TTA. They are superseded by
exp07 and should not be cited.

### exp07 — three pretraining seeds, ECO without RC

Two changes to exp06, same corpus and hyperparameters:

1. **Pretraining is repeated with seeds 0, 1, 2** → `pretrain_s<seed>/`. Fine-tune seed *k* uses
   encoder *k*, so each jepa row is three independent (pretrain, fine-tune) pairs and its spread
   finally includes pretraining variance. ECO/ENH splits pair `1933→s0, 1969→s1, 2020→s2`. The random
   arm is unchanged.
2. **`eco` runs with `--rc off`** — no reverse complement anywhere.

Budget on one GPU: 3 × 2.1 h pretraining + ~8.5 h of fine-tunes ≈ 15 h (`-t 2-00`). The corpus cache
sits at the run root, so the three seeds parse `corpus_v5` once.

## Files

| File | Role |
|---|---|
| `model.py` | encoder, predictor, projector, classifier, data loading, GPU augmentation (`augment(..., rc=)`) |
| `pretrain.py` | pretraining + probes → `pretrain_s<seed>/` (old runs keep `pretrain/`) |
| `finetune.py` | `--task fullset\|anell\|eco\|enh --init jepa\|random --seed N --rc auto\|on\|off` → `finetune/<task>_<init>_s<seed>/` |
| `noise_eval.py` | scores finished fullset fine-tunes on the 15 SIM sets → `noise/` (summary, ensemble, report) |
| `report.py` | `report.md` + `report.png`, mean ± std over seeds |
| `expNN/` | configs, results and logs of each run (checkpoints untracked) |

`recipe.slurm` (gitignored) runs the whole exp07 pipeline on one GPU. Every stage skips work already
done, so the job resumes on resubmission.

## Running

```bash
RUN=/save/runs/exp07
for SEED in 0 1 2; do
  python pretrain.py --corpus-dir /save/corpus_v5 --data-path /data --save-dir $RUN --seed $SEED
done
python finetune.py --task fullset --init jepa --seed 0 --encoder $RUN/pretrain_s0/encoder.pt \
    --data-path /data --save-dir $RUN
python finetune.py --task eco --init jepa --seed 1933 --rc off --encoder $RUN/pretrain_s0/encoder.pt \
    --data-path /data --save-dir $RUN
python report.py --save-dir $RUN
```

Or `sbatch recipe.slurm`. For a smoke test use a throwaway `--save-dir` with
`--max-windows 20000 --steps 400 --warmup-steps 50 --eval-every 200 --probe-train-size 5000`.

What to watch during pretraining: `jepa`, `global` and `kmer` clearly below their `*_constant`
baselines and `mlm` below ~1.38; `tsim` well below 1 (exp03 collapsed at 0.97, exp04 ended at 0.56);
`distinct_views` ≈ 0.95; the CLS and mean-pool probe APs at or above their step-0 values, with RankMe
neither falling toward ~20 (exp02) nor jumping toward 288 (exp03). If the probe is still falling at
10k steps, stop the job — the fine-tunes would not be worth running.
