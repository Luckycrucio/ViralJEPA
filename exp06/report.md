# exp06 report

## Pretraining

60,000 steps, 2.1 h, last window (batch-mean baselines in brackets): jepa 0.7289 (0.8683), global 0.5730 (0.6407), kmer 0.3351 (0.4133), mlm 1.349 (acc 0.330), var 0.007, cov 2.1044, CLS std 0.314, token similarity 0.578, mask 0.36.

Frozen linear probe (train fullset_train, score fullset_test, RC-averaged features):

| encoder | features | AUROC | AP | RankMe |
|---|---|---|---|---|
| random init | CLS | 0.8404 | 0.1349 | 57.3 |
| random init | mean-pool | 0.8431 | 0.1249 | 47.8 |
| JEPA (EMA target) | CLS | 0.9089 | 0.3549 | 159.4 |
| JEPA (EMA target) | mean-pool | 0.8878 | 0.2630 | 156.2 |

## Fine-tuning (test set, mean ± std over seeds)

| task | init | seeds | AUROC | AP | AUROC RC-TTA | AP RC-TTA | AP 95% CI (RC, seed 0) | F1 RC | precision RC | recall RC |
|---|---|---|---|---|---|---|---|---|---|---|
| fullset | exp01 | 1 | 0.9145 | 0.4639 | 0.9224 | 0.5080 | | | | |
| anell | jepa | 3 | 0.8951 ± 0.0061 | 0.4724 ± 0.0131 | 0.9144 ± 0.0039 | 0.5166 ± 0.0080 | [0.502, 0.555] | 0.3901 ± 0.0501 | 0.7348 ± 0.0482 | 0.2710 ± 0.0572 |
| anell | random | 3 | 0.7908 ± 0.0032 | 0.2307 ± 0.0094 | 0.8216 ± 0.0069 | 0.2684 ± 0.0064 | [0.254, 0.302] | 0.1822 ± 0.0067 | 0.5870 ± 0.0333 | 0.1081 ± 0.0057 |
| eco | jepa | 3 | 0.8590 ± 0.0100 | 0.8623 ± 0.0097 | 0.8627 ± 0.0121 | 0.8654 ± 0.0124 | [0.822, 0.890] | 0.8023 ± 0.0085 | 0.7683 ± 0.0058 | 0.8395 ± 0.0124 |
| eco | random | 3 | 0.8681 ± 0.0130 | 0.8715 ± 0.0152 | 0.8759 ± 0.0109 | 0.8800 ± 0.0144 | [0.840, 0.904] | 0.8011 ± 0.0099 | 0.7522 ± 0.0264 | 0.8583 ± 0.0189 |
| enh | jepa | 3 | 0.8501 ± 0.0134 | 0.8630 ± 0.0167 | 0.8553 ± 0.0122 | 0.8675 ± 0.0127 | [0.810, 0.899] | 0.7786 ± 0.0037 | 0.7463 ± 0.0166 | 0.8150 ± 0.0268 |
| enh | random | 3 | 0.8507 ± 0.0046 | 0.8596 ± 0.0048 | 0.8524 ± 0.0084 | 0.8624 ± 0.0064 | [0.808, 0.897] | 0.7725 ± 0.0070 | 0.7180 ± 0.0442 | 0.8417 ± 0.0437 |
| fullset | jepa | 3 | 0.9341 ± 0.0051 | 0.6094 ± 0.0096 | 0.9417 ± 0.0059 | 0.6347 ± 0.0041 | [0.594, 0.670] | 0.6022 ± 0.0098 | 0.7362 ± 0.0330 | 0.5106 ± 0.0171 |
| fullset | random | 3 | 0.9181 ± 0.0048 | 0.5732 ± 0.0047 | 0.9314 ± 0.0033 | 0.6167 ± 0.0051 | [0.568, 0.646] | 0.5942 ± 0.0062 | 0.7748 ± 0.0470 | 0.4840 ± 0.0233 |

fullset = fullset_test (551 viral / 26,405). anell = test_data_anell (1,348 viral / 27,644), anelloviruses unseen in pretraining and fine-tuning. eco / enh = OtherDatasets ECO (81 bp, 461 positive / 927) and ENH (200 bp, 200 / 400), centred and N-padded to 300 bp; their seeds are the three dataset splits (1933, 1969, 2020), so the std includes split variance. Threshold = best F1 on validation.

### OtherDatasets (test set, RC-TTA, mean ± std over the three splits)

| task | init | splits | accuracy | MCC | F1 | AUROC | AP |
|---|---|---|---|---|---|---|---|
| eco | jepa | 3 | 0.7943 ± 0.0080 | 0.5914 ± 0.0165 | 0.8023 ± 0.0085 | 0.8627 ± 0.0121 | 0.8654 ± 0.0124 |
| eco | random | 3 | 0.7878 ± 0.0153 | 0.5829 ± 0.0263 | 0.8011 ± 0.0099 | 0.8759 ± 0.0109 | 0.8800 ± 0.0144 |
| enh | jepa | 3 | 0.7683 ± 0.0042 | 0.5400 ± 0.0054 | 0.7786 ± 0.0037 | 0.8553 ± 0.0122 | 0.8675 ± 0.0127 |
| enh | random | 3 | 0.7517 ± 0.0209 | 0.5155 ± 0.0335 | 0.7725 ± 0.0070 | 0.8524 ± 0.0084 | 0.8624 ± 0.0064 |

Accuracy, MCC and F1 at the best-F1 threshold on validation.

