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
(exp07, plain single-pass, AUROC ×100, mean ± std over three independent pretrain/fine-tune pairs):

| Benchmark | ConvCLS random | + ViralJEPA | article best single |
|---|---|---|---|
| OOD / anell (unseen family) | 79.08 ± 0.32 | **87.00 ± 2.42** | 85.03 (DB2-C1) |
| VM / fullset | 91.81 ± 0.48 | 93.25 ± 0.74 | 94.77 (FE-C1) |
| ECO | 87.82 ± 1.09 | 86.47 ± 1.16 | — |
| ENH | 85.07 ± 0.46 | 84.69 ± 1.13 | 84.05 (GE-C3) |

Pretraining pays where the test distribution moves away from training — an unseen viral family — and
does nothing on in-distribution regulatory tasks. That dissociation is the finding; a uniform gain
would have been a weaker result.

**State the claim as random vs jepa, not against the article.** The OOD gap between the two arms is
~8 points and the arms do not overlap at one sigma, which is the claim this work supports. The
cross-paper comparison does not survive the same test: 87.00 ± 2.42 overlaps 85.03, and the worst of
the three seeds (84.55) falls below it. exp06 appeared to clear the article's best by 4.5 points
only because its three fine-tuning seeds shared one encoder, so its ±0.61 measured fine-tuning noise
alone; with three encoders the spread is four times larger (see exp07 below).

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
  profile. No label is used — only which windows share a record, and how far apart in it they sit.

Since exp08 the sequence-level half is conditioned and averaged (`--views-per-record`, default 4):
four partners are drawn per step, each predicted with its own separation `log1p(|start_A − start_B|)`
as sinusoidal features, and windows whose record holds a single window are dropped from the term.
Without the conditioning, B is a *random* window of the record, so the predictor's loss-minimising
output is the record centroid and the loss is floored at the within-record variance however good the
encoder becomes — which is why the global term reached only ~10% below its batch-mean baseline in
exp07 while the token and k-mer terms reached 16–19%. The separation enters the predictor only; it
is discarded after pretraining, so the encoder never reads a distance.

```
L = L_jepa + L_global + L_kmer + L_mlm + L_var(z; γ=1) + 0.04 · L_cov(z)
```

One pretraining step, as implemented (the classifier is not part of it: fine-tuning keeps only the
EMA target encoder and puts an MLP on its CLS output):

```mermaid
flowchart TD
    subgraph Views["Two views per step"]
        A["Window A, 300 bp<br/>RC + ±5 bp shift"]
        B["Window B x 4, 300 bp<br/>other windows of the same record<br/>own RC + shift each"]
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
    B --> DIST["Separation<br/>log1p(|start_A − start_B|)<br/>sinusoidal, 64 dims"]
    CCLS --> PROJ["Projector<br/>288→1024→1024"]
    CCLS --> KH["4-mer head<br/>Linear 288→256"]
    PROJ --> GP["Global predictor<br/>1024+64→1024→1024<br/>conditioned on the separation"]
    DIST --> GP

    A --> TEA["Target encoder (EMA), full window A"]
    TEA --> TT["Mean of the last 3 blocks' tokens<br/>each LayerNorm'd, no affine"]
    B --> TEB["Target encoder (EMA), clean window B"]
    TEB --> TPROJ["Target projector (EMA)<br/>on B's CLS"]
    B --> KP["4-mer profile of B<br/>both strands"]

    PRED --> LJ["L_jepa: MSE on every<br/>JEPA span token"]
    TT --> LJ
    MLMH --> LM["L_mlm: cross-entropy on the<br/>bases of the scattered MLM tokens"]
    GP --> LG["L_global: 1 − cos,<br/>averaged over the 4 partners<br/>singleton records masked out"]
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
| Projector / global predictor | 288→1024→1024 / (1024+64)→1024→1024 on the CLS, the 64 being the separation features | 3.51M |
| Classifier | CLS → MLP 288→512→128→1, focal loss (α 0.75, γ 2) | 6.27M total |

Pretraining: 60k steps × batch 512, AdamW 5e-4 → 1e-6, 3k warmup, bf16. ~2.1 h on one GPU through
exp07; ~3.0–3.5 h from exp08, which runs four target-encoder passes on partners per step instead of
one (`--views-per-record 2` roughly halves the extra cost).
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
| exp06 | 0.909 | 0.355 | 159.4 | 0.635 ± 0.004 | 0.617 ± 0.005 | 0.517 ± 0.008 | 0.268 ± 0.006 |
| **exp07** | **0.912 ± 0.003** | **0.367 ± 0.009** | 159.7 ± 1.2 | **0.633 ± 0.003** | 0.617 ± 0.005 | **0.487 ± 0.033** | 0.268 ± 0.006 |

From exp07 the probe row is itself a mean ± std over three pretraining seeds; earlier rows are one
encoder. Note what that costs the anell column: 0.517 ± 0.008 becomes 0.487 ± 0.033.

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

**What exp07 found.** Pretraining itself is reproducible — probe AUROC 0.912 ± 0.003, RankMe
159.7 ± 1.2, all three seeds at 2.08 h with near-identical collapse diagnostics. The variance is
downstream and it is specific to the OOD task: anell AUROC 0.9029 / 0.8617 / 0.8455, a 5.7-point
spread, against 0.0074 on fullset. Comparing with exp06 (3 fine-tuning seeds, one encoder,
±0.0061) puts the pretraining component at ~0.023, roughly four times the fine-tuning component —
though exp07 ties encoder *k* to fine-tune seed *k*, so the two cannot be separated cleanly without
a 3 × 3 design.

Two things worth knowing before trusting any pretraining-side diagnostic:

- **The frozen probe does not predict downstream OOD.** Probe AUROC ranks the encoders
  s2 (0.9160) > s1 (0.9109) > s0 (0.9089); anell AUROC ranks them s0 (0.9029) > s1 (0.8617) >
  s2 (0.8455) — exactly reversed. Probe AP is not monotone either, but the seed with the lowest
  probe AP (s0, 0.3549) is the best OOD. The probe is a collapse detector, not a model-selection
  criterion.
- **The one quantity that did track anell was how well the same-genome task was solved.** The
  global term's deficit against its batch-mean baseline ranks s0 10.6% > s1 9.4% > s2 8.7%, the same
  order as anell AUROC, while the jepa and k-mer deficits rank backwards. With n = 3 a perfect rank
  match happens one time in six, so this is a hypothesis — and it is the hypothesis exp08 is built
  to test, with GCS as the instrument.

`eco` with `--rc off` is a wash that changes direction with the metric: random wins the
threshold-free scores (AUROC 0.8782 vs 0.8647, AP 0.8803 vs 0.8588) and jepa wins the thresholded
ones (accuracy 0.8040 vs 0.7893, MCC 0.6092 vs 0.5859), trading recall for precision. With three
splits and gaps this size, neither direction is claimed; what it adds is a second in-distribution
task where pretraining does not help, which strengthens the dissociation rather than weakening it.

What pretraining does buy everywhere, including where it buys no accuracy, is convergence: best
epoch 39 ± 18 vs 106 ± 5 on fullset, 44 ± 16 vs 102 ± 10 on anell, 12 ± 2 vs 44 ± 2 on eco,
11 ± 3 vs 86 ± 19 on enh — 2–8× fewer epochs and about half the wall clock. The random arm reaches
or nearly reaches the 120-epoch cap on both large tasks, so its numbers are also the ones most at
risk of being budget-limited rather than converged.

### exp08 — a well-posed same-genome objective, and a way to measure it

Same corpus_v5, same three pretraining seeds, same four tasks and two arms as exp07. Three changes
to pretraining, one new measurement, plus the SIM stage exp07 never ran and logits for fusion.

**Why these three.** The same-genome term is the novel part of this design and also its weakest: it
sits only ~10% below its baseline, and it is the only logged quantity whose ordering matched anell.
Measured on corpus_v5 with centred 4-mer profiles, windows of one record agree far less than the
objective assumes — alignment 0.203 overall but 0.019 on human, where 85% of same-record pairs sit
more than 10 Mbp apart and score 0.009, indistinguishable from unrelated. About 36% of draws carry
no usable signal.

1. **The global predictor is conditioned on the A→B separation.** Removes the centroid floor
   described in *Method*. Sinusoidal features of `log1p(|Δstart|)`: no bin count, nothing to tune.
2. **Four partners per step** (`--views-per-record 4`), each predicted with its own separation and
   the losses averaged — not the targets, which would make the conditioning meaningless. Partners
   pass only through the no-grad target encoder.
3. **Singleton records are dropped from the global term.** 4.81% of corpus_v5 draws, all ViraMiner,
   whose every window is its own record; their "partner" was the window itself, so the term was
   averaging in an augmentation invariance. `global_viraminer` is NaN in `history.csv` by design.

**Genome Consistency Score.** 2% of records are held out of training and a fixed probe set
(2,000 records × 8 windows) is written once to `<run>/gcs_probe.npz` and reused by every seed. At
each eval and in `probe_test.json`, for CLS and mean-pool features: AUC (a same-record pair scoring
above a different-record pair of the same category), alignment, retrieval@1 and uniformity, split
near (<1 kb) vs far (>10 kb) and broken out per category, against two floors computed by the same
code — a random encoder and raw 4-mer profiles.

| 4-mer floor on corpus_v5 | overall | bacteria | virus_eukaryotic | virus_prokaryotic | human |
|---|---|---|---|---|---|
| AUC | 0.805 | 0.814 | 0.800 | 0.780 | 0.518 |

Two design points that keep the number honest. Pairs must be **≥ 300 bp apart**: below the window
length two windows share literal sequence, and overlapping pairs score 0.60–0.68 in every category
including human (true value 0.10) — that is copying, not genome consistency. And the **near/far
split** exists because a model that wins only on near pairs has learned local continuity rather than
which genome a window came from.

GCS needs no fine-tuning and no evaluation set, so it ranks pretraining runs on its own — which
makes an ablation ladder affordable (2.1–3.5 h per config per seed, no classifiers) instead of one
bundled sweep.

**Fine-tuning.** Checkpoints are picked on a 3-epoch trailing mean of validation AP and saved as the
average of the last 5 epochs' weights (SWA, collected only after the freeze boundary) — both fixed
constants. exp07's pretrained arm stopped at epochs 27/58/48 on anell while the random arm sat at
94–113: a flat validation curve whose argmax jumps is a free source of seed variance. `result.json`
records `selection_ap_rc_smoothed` (what selected the checkpoint) next to `validation_ap_rc` (the
saved model's own score).

**Logits.** Every run writes `<run>/logits/<task>_<init>_s<seed>_{validation,test}.csv` with
`id,label,logit,logit_rc,prob,prob_rc`, both arms, SIM included, ids stable so files from different
models column-join. `logit_rc` is the mean of the forward and reverse-complement **logits**;
`prob_rc` is the mean of the two **probabilities**, which is what every metric in this repo has
always used, so no published number moves. Validation is saved because fusion weights and
calibration must be fitted off-test. `report.py` merges the per-run manifest shards into
`logits/manifest.json`.

**SIM.** Runs as a pipeline stage. Copies whose row count is far below the median are detected
(`SIM/noise_5/seed_5002` is truncated in the published archive), still scored and written, but left
out of the summary means and the ensemble and named in `noise/report.md`.

**Considered and dropped**, with the reason, so they are not re-proposed: UHGG contig-to-genome
grouping (touches only bacteria, the category that matters least); distance-biased partner sampling
(measured to help human 12× but *cost* eukaryotic viruses ~7%, and change 1 addresses the same
problem properly); a heteroscedastic global loss (its attenuation weights by predictability, which
ranks bacteria 0.318 > virus_euk 0.274 > virus_prok 0.246, so it would shift gradient toward
bacteria and away from prokaryotic viruses); any contrastive or hard-negative term (the hardest
different-record negative beats the true positive 98.7% of the time, so record identity is not a
well-posed discriminative task at 300 bp — which also means the existing negative-free `L_global`
was the right choice). Deferred until held-out families exist, because only OOD can judge them: an
RC-tied CNN stem, k-mer weight decay, a `[CLS ; mean-pool]` classifier readout, and corpus-mix
changes.

**Leakage.** Nothing in exp08 reads `test_data_anell`, ECO/ENH test or `fullset_test` outside the
final reported metrics. The periodic probe scores `fullset_validation`; GCS scores held-out corpus
records. Record identity and window offset are intrinsic to an unlabeled FASTA; the `category` field
is a label proxy and is used only for logging and probe stratification, never as a training signal.

**The open methodological problem.** exp02–exp07 is six design iterations each evaluated on anell,
so anell is not a clean held-out estimate for choices made after seeing it. exp08 adds no knob tuned
on it, but the fix is structural: hold out 8–10 viral families, tune on those, and keep
Anelloviridae sealed for a single final read.

Budget on one GPU: ~3.0–3.5 h × 3 pretraining, ~8.5 h of fine-tunes, ~1 h SIM ≈ 20 h (`-t 2-00`).

## Files

| File | Role |
|---|---|
| `model.py` | encoder, predictor, projector, classifier, data loading, GPU augmentation (`augment(..., rc=)`) |
| `pretrain.py` | pretraining + probes + genome consistency → `pretrain_s<seed>/` (old runs keep `pretrain/`) |
| `finetune.py` | `--task fullset\|anell\|eco\|enh --init jepa\|random --seed N --rc auto\|on\|off` → `finetune/<task>_<init>_s<seed>/` |
| `noise_eval.py` | scores finished fullset fine-tunes on the 15 SIM sets → `noise/` (summary, ensemble, report) |
| `report.py` | `report.md` + `report.png`, mean ± std over seeds; merges `logits/manifest.json` |
| `<run>/gcs_probe.npz` | the fixed genome-consistency probe set, written once and shared by every seed |
| `<run>/logits/` | `<task>_<init>_s<seed>_{validation,test}.csv` + `manifest.json`, for downstream fusion |
| `expNN/` | configs, results and logs of each run (checkpoints untracked) |

`recipe.slurm` (gitignored) runs the whole exp08 pipeline on one GPU. Every stage skips work already
done, so the job resumes on resubmission.

## Running

```bash
RUN=/save/runs/exp08
for SEED in 0 1 2; do
  python pretrain.py --corpus-dir /save/corpus_v5 --data-path /data --save-dir $RUN --seed $SEED
done
python finetune.py --task fullset --init jepa --seed 0 --encoder $RUN/pretrain_s0/encoder.pt \
    --data-path /data --save-dir $RUN
python finetune.py --task eco --init jepa --seed 1933 --rc off --encoder $RUN/pretrain_s0/encoder.pt \
    --data-path /data --save-dir $RUN
python noise_eval.py --run-dir $RUN --data-path /data --noise-dir /data/SIM --workers 4
python report.py --save-dir $RUN
```

Or `sbatch recipe.slurm`. For a smoke test use a throwaway `--save-dir` with
`--max-windows 20000 --steps 400 --warmup-steps 50 --eval-every 200 --probe-train-size 5000
--gcs-holdout 0.25 --gcs-records 50 --gcs-windows 4` — the GCS defaults assume the full corpus, and
on a truncated one too few records survive the holdout to fill the probe set.

What to watch during pretraining: `jepa`, `global` and `kmer` clearly below their `*_constant`
baselines and `mlm` below ~1.38; `tsim` well below 1 (exp03 collapsed at 0.97, exp04 ended at 0.56);
`distinct_views` ≈ 0.95; the CLS and mean-pool probe APs at or above their step-0 values, with RankMe
neither falling toward ~20 (exp02) nor jumping toward 288 (exp03). If the probe is still falling at
10k steps, stop the job — the fine-tunes would not be worth running.

From exp08, watch `gcs_auc` in `probe_history.csv` ahead of the probe: it is the only logged
quantity that measures what the sequence-level objective is for, and unlike the probe it is not
anti-correlated with downstream OOD (see exp07). It should rise above the 0.805 4-mer floor; if it
has not by 10k steps, the objective is not doing its job and the run is not worth finishing. Check
`gcs_auc_near` against `gcs_auc_far` too — a gap that widens in favour of `near` means the encoder
is learning local continuity rather than genome identity. `uniformity` should stay near 0; a rise
means the representation is collapsing. `align_gap` in `history.csv` is the same contrast measured
in-batch every step, and `global_<category>` shows which categories the term is actually learning
from (`global_viraminer` is NaN by design: every ViraMiner record is a singleton).
