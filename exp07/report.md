# exp07 report

## Pretraining

**seed 0** (pretrain_s0): 60,000 steps, 2.1 h, last window (batch-mean baselines in brackets): jepa 0.7289 (0.8683), global 0.5730 (0.6407), kmer 0.3351 (0.4133), mlm 1.349 (acc 0.330), var 0.007, cov 2.1044, CLS std 0.314, token similarity 0.578, mask 0.36.

**seed 1** (pretrain_s1): 60,000 steps, 2.1 h, last window (batch-mean baselines in brackets): jepa 0.7255 (0.8724), global 0.5913 (0.6523), kmer 0.3344 (0.4129), mlm 1.350 (acc 0.328), var 0.007, cov 2.1047, CLS std 0.304, token similarity 0.579, mask 0.36.

**seed 2** (pretrain_s2): 60,000 steps, 2.1 h, last window (batch-mean baselines in brackets): jepa 0.6951 (0.8515), global 0.6238 (0.6830), kmer 0.3353 (0.4143), mlm 1.351 (acc 0.329), var 0.007, cov 2.1059, CLS std 0.306, token similarity 0.592, mask 0.36.

Frozen linear probe (train fullset_train, score fullset_test, RC-averaged features):

| seed | encoder | features | AUROC | AP | RankMe |
|---|---|---|---|---|---|
| 0 | random init | CLS | 0.8404 | 0.1349 | 57.3 |
| 0 | random init | mean-pool | 0.8431 | 0.1249 | 47.8 |
| 0 | JEPA (EMA target) | CLS | 0.9089 | 0.3549 | 159.4 |
| 0 | JEPA (EMA target) | mean-pool | 0.8878 | 0.2630 | 156.2 |
| 1 | random init | CLS | 0.8356 | 0.1255 | 51.1 |
| 1 | random init | mean-pool | 0.8404 | 0.1238 | 43.3 |
| 1 | JEPA (EMA target) | CLS | 0.9109 | 0.3777 | 158.3 |
| 1 | JEPA (EMA target) | mean-pool | 0.8878 | 0.2568 | 157.2 |
| 2 | random init | CLS | 0.8490 | 0.1400 | 58.5 |
| 2 | random init | mean-pool | 0.8464 | 0.1335 | 44.4 |
| 2 | JEPA (EMA target) | CLS | 0.9160 | 0.3679 | 161.2 |
| 2 | JEPA (EMA target) | mean-pool | 0.8942 | 0.2914 | 155.0 |

Across the 3 pretraining seeds, mean ± std:

| encoder | features | AUROC | AP | RankMe |
|---|---|---|---|---|
| random init | CLS | 0.8417 ± 0.0055 | 0.1335 ± 0.0060 | 55.6 ± 3.2 |
| random init | mean-pool | 0.8433 ± 0.0024 | 0.1274 ± 0.0043 | 45.2 ± 2.0 |
| JEPA (EMA target) | CLS | 0.9120 ± 0.0030 | 0.3668 ± 0.0093 | 159.7 ± 1.2 |
| JEPA (EMA target) | mean-pool | 0.8899 ± 0.0030 | 0.2704 ± 0.0150 | 156.1 ± 0.9 |

## Fine-tuning (test set, mean ± std over seeds)

| task | init | seeds | AUROC | AP | AUROC RC-TTA | AP RC-TTA | AP 95% CI (first seed) | F1 | precision | recall |
|---|---|---|---|---|---|---|---|---|---|---|
| fullset | exp01 | 1 | 0.9145 | 0.4639 | 0.9224 | 0.5080 | | | | |
| anell | jepa | 3 | 0.8700 ± 0.0242 | 0.4416 ± 0.0344 | 0.8895 ± 0.0219 | 0.4867 ± 0.0325 | [0.502, 0.555] | 0.3766 ± 0.0599 | 0.7220 ± 0.0503 | 0.2609 ± 0.0643 |
| anell | random | 3 | 0.7908 ± 0.0032 | 0.2307 ± 0.0094 | 0.8216 ± 0.0069 | 0.2684 ± 0.0064 | [0.254, 0.302] | 0.1822 ± 0.0067 | 0.5870 ± 0.0333 | 0.1081 ± 0.0057 |
| eco | jepa | 3 | 0.8647 ± 0.0116 | 0.8588 ± 0.0101 | — | — | [0.838, 0.901] | 0.8037 ± 0.0179 | 0.8010 ± 0.0221 | 0.8077 ± 0.0354 |
| eco | random | 3 | 0.8782 ± 0.0109 | 0.8803 ± 0.0069 | — | — | [0.859, 0.915] | 0.8028 ± 0.0140 | 0.7521 ± 0.0253 | 0.8619 ± 0.0195 |
| enh | jepa | 3 | 0.8469 ± 0.0113 | 0.8603 ± 0.0105 | 0.8524 ± 0.0086 | 0.8649 ± 0.0077 | [0.810, 0.899] | 0.7723 ± 0.0139 | 0.7286 ± 0.0421 | 0.8250 ± 0.0248 |
| enh | random | 3 | 0.8507 ± 0.0046 | 0.8596 ± 0.0048 | 0.8524 ± 0.0084 | 0.8624 ± 0.0064 | [0.808, 0.897] | 0.7725 ± 0.0070 | 0.7180 ± 0.0442 | 0.8417 ± 0.0437 |
| fullset | jepa | 3 | 0.9325 ± 0.0074 | 0.6102 ± 0.0038 | 0.9416 ± 0.0064 | 0.6330 ± 0.0034 | [0.594, 0.670] | 0.6009 ± 0.0082 | 0.7305 ± 0.0346 | 0.5112 ± 0.0082 |
| fullset | random | 3 | 0.9181 ± 0.0048 | 0.5732 ± 0.0047 | 0.9314 ± 0.0033 | 0.6167 ± 0.0051 | [0.568, 0.646] | 0.5942 ± 0.0062 | 0.7748 ± 0.0470 | 0.4840 ± 0.0233 |

fullset = fullset_test (551 viral / 26,405). anell = test_data_anell (1,348 viral / 27,644), anelloviruses unseen in pretraining and fine-tuning. eco / enh = OtherDatasets ECO (81 bp, 461 positive / 927) and ENH (200 bp, 200 / 400), centred and N-padded to 300 bp; their seeds are the three dataset splits (1933, 1969, 2020), so the std includes split variance. Threshold = best F1 on validation. eco is strand-specific (promoters): it is trained and scored without reverse complement, so its RC-TTA columns are empty and its F1 / precision / recall are the plain ones.

### OtherDatasets (test set, mean ± std over the three splits)

| task | init | splits | accuracy | MCC | F1 | AUROC | AP |
|---|---|---|---|---|---|---|---|
| eco | jepa | 3 | 0.8040 ± 0.0159 | 0.6092 ± 0.0317 | 0.8037 ± 0.0179 | 0.8647 ± 0.0116 | 0.8588 ± 0.0101 |
| eco | random | 3 | 0.7893 ± 0.0178 | 0.5859 ± 0.0336 | 0.8028 ± 0.0140 | 0.8782 ± 0.0109 | 0.8803 ± 0.0069 |
| enh | jepa | 3 | 0.7558 ± 0.0272 | 0.5187 ± 0.0461 | 0.7723 ± 0.0139 | 0.8524 ± 0.0086 | 0.8649 ± 0.0077 |
| enh | random | 3 | 0.7517 ± 0.0209 | 0.5155 ± 0.0335 | 0.7725 ± 0.0070 | 0.8524 ± 0.0084 | 0.8624 ± 0.0064 |

Accuracy, MCC and F1 at the best-F1 threshold on validation. RC-TTA on enh, plain on eco (strand-specific).

