## Data

| Set | Notes | Codes per note | Notes with none | Best possible recall@5 |
|---|---|---|---|---|
| MIMIC validation | 12,127 | 5.05 | 6% | 0.727 |
| MIMIC test | 12,364 | 4.99 | 6% | 0.730 |
| Case reports, dev | 44 | 2.30 | 20% | 0.931 |
| Case reports, test | 156 | 2.52 | 9% | 0.931 |

## TF-IDF baseline grid (MIMIC validation micro-F1)

| Run | Features | C=1 | C=4 | C=16 | C=64 |
|---|---|---|---|---|---|
| tfidf_full_uni | 52,996 | 0.635 | 0.640 | 0.617 | 0.583 |
| tfidf_full_bi | 1,318,870 | 0.609 | 0.636 | 0.640 | 0.640 |
| tfidf_narr_uni | 49,816 | 0.625 | 0.627 | 0.600 | 0.563 |
| tfidf_narr_bi | 1,188,566 | 0.592 | 0.622 | 0.626 | 0.624 |

## BERT runs

| Run | Train notes | Best epoch | Val micro-F1 | Val R@5 | Val mAP | PMC dev micro-F1 | PMC dev R@5 | PMC dev mAP | Hours |
|---|---|---|---|---|---|---|---|---|---|
| final_rpm_laat_c8 | 97,797 | 3 | 0.735 | 0.607 | 0.813 | 0.761 | 0.871 | 0.869 | 1.9 |
| final_rpm_laat_c8_narr | 97,797 | 3 | 0.728 | 0.599 | 0.800 | 0.748 | 0.842 | 0.857 | 1.5 |
| s1_bert_laat_c8 | 20,000 | 3 | 0.682 | 0.566 | 0.754 | 0.606 | 0.713 | 0.676 | 0.5 |
| s1_bio_clsmax_c8 | 20,000 | 3 | 0.675 | 0.561 | 0.746 | 0.634 | 0.752 | 0.731 | 0.9 |
| s1_bio_clsmean_c8 | 20,000 | 3 | 0.637 | 0.542 | 0.722 | 0.458 | 0.663 | 0.685 | 0.5 |
| s1_bio_laat_c1 | 20,000 | 3 | 0.546 | 0.471 | 0.625 | 0.599 | 0.683 | 0.715 | 0.1 |
| s1_bio_laat_c2 | 20,000 | 3 | 0.608 | 0.516 | 0.682 | 0.635 | 0.713 | 0.741 | 0.2 |
| s1_bio_laat_c4 | 20,000 | 3 | 0.642 | 0.543 | 0.718 | 0.681 | 0.782 | 0.829 | 0.3 |
| s1_bio_laat_c8 | 20,000 | 3 | 0.707 | 0.584 | 0.777 | 0.703 | 0.772 | 0.758 | 0.5 |
| s1_bio_laat_c8_hm1 | 20,000 | 3 | 0.659 | 0.555 | 0.734 | 0.640 | 0.743 | 0.719 | 0.5 |
| s1_bio_laat_c8_narr | 20,000 | 3 | 0.674 | 0.560 | 0.743 | 0.624 | 0.733 | 0.783 | 0.4 |
| s1_rpm_laat_c8 | 20,000 | 3 | 0.722 | 0.596 | 0.795 | 0.785 | 0.881 | 0.896 | 0.5 |
| s1_rpm_laat_c8_narr | 20,000 | 3 | 0.714 | 0.587 | 0.783 | 0.764 | 0.851 | 0.909 | 0.4 |
| s1_rpm_laat_c8_seed1 | 20,000 | 3 | 0.723 | 0.597 | 0.796 | 0.759 | 0.871 | 0.909 | 0.5 |
| s1_rpm_laat_c8_seed2 | 20,000 | 3 | 0.724 | 0.597 | 0.796 | 0.748 | 0.851 | 0.868 | 0.5 |
| smoke_laat | 2,000 | 1 | 0.300 | 0.283 | 0.352 |  | |  | 0.1 |

## Final: MIMIC test (held-out patients)

| System | Micro-F1 | Precision | Recall | Macro-F1 | Recall@5 | Recall@10 | mAP | All true codes in top 5 |
|---|---|---|---|---|---|---|---|---|
| Code frequency (no text) | 0.302 [0.299, 0.305] | 0.245 | 0.393 | 0.062 | 0.292 [0.289, 0.296] | 0.442 | 0.359 | 0.063 |
| TF-IDF + logistic regression | 0.647 [0.644, 0.650] | 0.623 | 0.673 | 0.587 | 0.547 [0.543, 0.551] | 0.780 | 0.726 | 0.237 |
| TF-IDF, narrative sections | 0.631 [0.627, 0.634] | 0.616 | 0.646 | 0.568 | 0.535 [0.531, 0.539] | 0.758 | 0.701 | 0.219 |
| BERT chunks + label attention | 0.742 [0.738, 0.745] | 0.744 | 0.739 | 0.692 | 0.614 [0.610, 0.618] | 0.851 | 0.818 | 0.327 |
| BERT, narrative sections | 0.732 [0.729, 0.736] | 0.740 | 0.725 | 0.681 | 0.606 [0.602, 0.611] | 0.838 | 0.806 | 0.309 |
| TF-IDF + BERT ensemble | 0.737 [0.734, 0.740] | 0.736 | 0.739 | 0.685 | 0.609 [0.605, 0.613] | 0.848 | 0.811 | 0.323 |

## Final: Case-report test set, threshold from MIMIC validation

| System | Micro-F1 | Precision | Recall | Macro-F1 | Recall@5 | Recall@10 | mAP | All true codes in top 5 |
|---|---|---|---|---|---|---|---|---|
| Code frequency (no text) | 0.178 [0.150, 0.206] | 0.117 | 0.372 | 0.034 | 0.285 [0.238, 0.332] | 0.443 | 0.266 | 0.120 |
| TF-IDF + logistic regression | 0.483 [0.439, 0.526] | 0.556 | 0.427 | 0.370 | 0.672 [0.630, 0.716] | 0.840 | 0.607 | 0.444 |
| TF-IDF, narrative sections | 0.519 [0.474, 0.561] | 0.541 | 0.499 | 0.444 | 0.654 [0.608, 0.702] | 0.819 | 0.599 | 0.465 |
| BERT chunks + label attention | 0.735 [0.698, 0.771] | 0.637 | 0.868 | 0.722 | 0.830 [0.787, 0.870] | 0.957 | 0.850 | 0.718 |
| BERT, narrative sections | 0.736 [0.700, 0.769] | 0.638 | 0.870 | 0.722 | 0.840 [0.796, 0.881] | 0.964 | 0.865 | 0.754 |
| TF-IDF + BERT ensemble | 0.762 [0.727, 0.795] | 0.732 | 0.794 | 0.698 | 0.817 [0.775, 0.861] | 0.957 | 0.825 | 0.697 |

## Final: Case-report test set, threshold from the case-report dev set

| System | Micro-F1 | Precision | Recall | Macro-F1 | Recall@5 | Recall@10 | mAP | All true codes in top 5 |
|---|---|---|---|---|---|---|---|---|
| Code frequency (no text) | 0.224 [0.181, 0.267] | 0.253 | 0.201 | 0.017 | 0.285 [0.238, 0.332] | 0.443 | 0.266 | 0.120 |
| TF-IDF + logistic regression | 0.527 [0.488, 0.564] | 0.487 | 0.575 | 0.461 | 0.672 [0.630, 0.716] | 0.840 | 0.607 | 0.444 |
| TF-IDF, narrative sections | 0.515 [0.469, 0.559] | 0.545 | 0.489 | 0.439 | 0.654 [0.608, 0.702] | 0.819 | 0.599 | 0.465 |
| BERT chunks + label attention | 0.752 [0.713, 0.787] | 0.745 | 0.758 | 0.666 | 0.830 [0.787, 0.870] | 0.957 | 0.850 | 0.718 |
| BERT, narrative sections | 0.763 [0.725, 0.800] | 0.763 | 0.763 | 0.688 | 0.840 [0.796, 0.881] | 0.964 | 0.865 | 0.754 |
| TF-IDF + BERT ensemble | 0.762 [0.725, 0.796] | 0.771 | 0.753 | 0.689 | 0.817 [0.775, 0.861] | 0.957 | 0.825 | 0.697 |

## Paired bootstrap tests (10,000 resamples of notes; difference = A - B)

| A | B | Set | Threshold from | Metric | Difference | 95% interval | p |
|---|---|---|---|---|---|---|---|
| Code frequency (no text) | TF-IDF + logistic regression | mimic_test | mimic_val | micro_f1 | -0.345 | [-0.349, -0.342] | <0.001 |
| Code frequency (no text) | TF-IDF + logistic regression | mimic_test | mimic_val | recall_at_5 | -0.255 | [-0.259, -0.251] | <0.001 |
| Code frequency (no text) | TF-IDF + logistic regression | mimic_test | mimic_val | map | -0.366 | [-0.371, -0.362] | <0.001 |
| Code frequency (no text) | TF-IDF + logistic regression | pmc_test | mimic_val | micro_f1 | -0.306 | [-0.349, -0.263] | <0.001 |
| Code frequency (no text) | TF-IDF + logistic regression | pmc_test | mimic_val | recall_at_5 | -0.387 | [-0.441, -0.335] | <0.001 |
| Code frequency (no text) | TF-IDF + logistic regression | pmc_test | mimic_val | map | -0.341 | [-0.394, -0.291] | <0.001 |
| Code frequency (no text) | TF-IDF + logistic regression | pmc_test | pmc_dev | micro_f1 | -0.303 | [-0.353, -0.251] | <0.001 |
| Code frequency (no text) | TF-IDF, narrative sections | mimic_test | mimic_val | micro_f1 | -0.329 | [-0.333, -0.325] | <0.001 |
| Code frequency (no text) | TF-IDF, narrative sections | mimic_test | mimic_val | recall_at_5 | -0.243 | [-0.247, -0.239] | <0.001 |
| Code frequency (no text) | TF-IDF, narrative sections | mimic_test | mimic_val | map | -0.341 | [-0.346, -0.337] | <0.001 |
| Code frequency (no text) | TF-IDF, narrative sections | pmc_test | mimic_val | micro_f1 | -0.341 | [-0.383, -0.300] | <0.001 |
| Code frequency (no text) | TF-IDF, narrative sections | pmc_test | mimic_val | recall_at_5 | -0.369 | [-0.426, -0.317] | <0.001 |
| Code frequency (no text) | TF-IDF, narrative sections | pmc_test | mimic_val | map | -0.333 | [-0.386, -0.283] | <0.001 |
| Code frequency (no text) | TF-IDF, narrative sections | pmc_test | pmc_dev | micro_f1 | -0.291 | [-0.346, -0.235] | <0.001 |
| Code frequency (no text) | BERT chunks + label attention | mimic_test | mimic_val | micro_f1 | -0.440 | [-0.444, -0.436] | <0.001 |
| Code frequency (no text) | BERT chunks + label attention | mimic_test | mimic_val | recall_at_5 | -0.322 | [-0.326, -0.318] | <0.001 |
| Code frequency (no text) | BERT chunks + label attention | mimic_test | mimic_val | map | -0.458 | [-0.463, -0.454] | <0.001 |
| Code frequency (no text) | BERT chunks + label attention | pmc_test | mimic_val | micro_f1 | -0.557 | [-0.597, -0.518] | <0.001 |
| Code frequency (no text) | BERT chunks + label attention | pmc_test | mimic_val | recall_at_5 | -0.545 | [-0.598, -0.493] | <0.001 |
| Code frequency (no text) | BERT chunks + label attention | pmc_test | mimic_val | map | -0.584 | [-0.632, -0.536] | <0.001 |
| Code frequency (no text) | BERT chunks + label attention | pmc_test | pmc_dev | micro_f1 | -0.527 | [-0.578, -0.476] | <0.001 |
| Code frequency (no text) | BERT, narrative sections | mimic_test | mimic_val | micro_f1 | -0.431 | [-0.435, -0.427] | <0.001 |
| Code frequency (no text) | BERT, narrative sections | mimic_test | mimic_val | recall_at_5 | -0.314 | [-0.318, -0.310] | <0.001 |
| Code frequency (no text) | BERT, narrative sections | mimic_test | mimic_val | map | -0.446 | [-0.451, -0.442] | <0.001 |
| Code frequency (no text) | BERT, narrative sections | pmc_test | mimic_val | micro_f1 | -0.558 | [-0.594, -0.523] | <0.001 |
| Code frequency (no text) | BERT, narrative sections | pmc_test | mimic_val | recall_at_5 | -0.555 | [-0.608, -0.504] | <0.001 |
| Code frequency (no text) | BERT, narrative sections | pmc_test | mimic_val | map | -0.599 | [-0.643, -0.555] | <0.001 |
| Code frequency (no text) | BERT, narrative sections | pmc_test | pmc_dev | micro_f1 | -0.539 | [-0.589, -0.489] | <0.001 |
| Code frequency (no text) | TF-IDF + BERT ensemble | mimic_test | mimic_val | micro_f1 | -0.435 | [-0.439, -0.432] | <0.001 |
| Code frequency (no text) | TF-IDF + BERT ensemble | mimic_test | mimic_val | recall_at_5 | -0.317 | [-0.321, -0.313] | <0.001 |
| Code frequency (no text) | TF-IDF + BERT ensemble | mimic_test | mimic_val | map | -0.452 | [-0.456, -0.447] | <0.001 |
| Code frequency (no text) | TF-IDF + BERT ensemble | pmc_test | mimic_val | micro_f1 | -0.584 | [-0.620, -0.548] | <0.001 |
| Code frequency (no text) | TF-IDF + BERT ensemble | pmc_test | mimic_val | recall_at_5 | -0.532 | [-0.591, -0.476] | <0.001 |
| Code frequency (no text) | TF-IDF + BERT ensemble | pmc_test | mimic_val | map | -0.559 | [-0.608, -0.511] | <0.001 |
| Code frequency (no text) | TF-IDF + BERT ensemble | pmc_test | pmc_dev | micro_f1 | -0.538 | [-0.590, -0.486] | <0.001 |
| TF-IDF + logistic regression | TF-IDF, narrative sections | mimic_test | mimic_val | micro_f1 | +0.016 | [+0.014, +0.019] | <0.001 |
| TF-IDF + logistic regression | TF-IDF, narrative sections | mimic_test | mimic_val | recall_at_5 | +0.012 | [+0.010, +0.015] | <0.001 |
| TF-IDF + logistic regression | TF-IDF, narrative sections | mimic_test | mimic_val | map | +0.025 | [+0.022, +0.028] | <0.001 |
| TF-IDF + logistic regression | TF-IDF, narrative sections | pmc_test | mimic_val | micro_f1 | -0.036 | [-0.069, -0.002] | 0.039 |
| TF-IDF + logistic regression | TF-IDF, narrative sections | pmc_test | mimic_val | recall_at_5 | +0.018 | [-0.019, +0.054] | 0.378 |
| TF-IDF + logistic regression | TF-IDF, narrative sections | pmc_test | mimic_val | map | +0.008 | [-0.027, +0.043] | 0.654 |
| TF-IDF + logistic regression | TF-IDF, narrative sections | pmc_test | pmc_dev | micro_f1 | +0.012 | [-0.024, +0.048] | 0.501 |
| TF-IDF + logistic regression | BERT chunks + label attention | mimic_test | mimic_val | micro_f1 | -0.095 | [-0.098, -0.092] | <0.001 |
| TF-IDF + logistic regression | BERT chunks + label attention | mimic_test | mimic_val | recall_at_5 | -0.067 | [-0.070, -0.064] | <0.001 |
| TF-IDF + logistic regression | BERT chunks + label attention | mimic_test | mimic_val | map | -0.092 | [-0.095, -0.089] | <0.001 |
| TF-IDF + logistic regression | BERT chunks + label attention | pmc_test | mimic_val | micro_f1 | -0.251 | [-0.298, -0.206] | <0.001 |
| TF-IDF + logistic regression | BERT chunks + label attention | pmc_test | mimic_val | recall_at_5 | -0.158 | [-0.204, -0.113] | <0.001 |
| TF-IDF + logistic regression | BERT chunks + label attention | pmc_test | mimic_val | map | -0.242 | [-0.295, -0.189] | <0.001 |
| TF-IDF + logistic regression | BERT chunks + label attention | pmc_test | pmc_dev | micro_f1 | -0.224 | [-0.269, -0.180] | <0.001 |
| TF-IDF + logistic regression | BERT, narrative sections | mimic_test | mimic_val | micro_f1 | -0.085 | [-0.088, -0.082] | <0.001 |
| TF-IDF + logistic regression | BERT, narrative sections | mimic_test | mimic_val | recall_at_5 | -0.059 | [-0.062, -0.056] | <0.001 |
| TF-IDF + logistic regression | BERT, narrative sections | mimic_test | mimic_val | map | -0.080 | [-0.083, -0.076] | <0.001 |
| TF-IDF + logistic regression | BERT, narrative sections | pmc_test | mimic_val | micro_f1 | -0.253 | [-0.298, -0.208] | <0.001 |
| TF-IDF + logistic regression | BERT, narrative sections | pmc_test | mimic_val | recall_at_5 | -0.168 | [-0.216, -0.121] | <0.001 |
| TF-IDF + logistic regression | BERT, narrative sections | pmc_test | mimic_val | map | -0.258 | [-0.309, -0.206] | <0.001 |
| TF-IDF + logistic regression | BERT, narrative sections | pmc_test | pmc_dev | micro_f1 | -0.236 | [-0.282, -0.191] | <0.001 |
| TF-IDF + logistic regression | TF-IDF + BERT ensemble | mimic_test | mimic_val | micro_f1 | -0.090 | [-0.093, -0.088] | <0.001 |
| TF-IDF + logistic regression | TF-IDF + BERT ensemble | mimic_test | mimic_val | recall_at_5 | -0.062 | [-0.064, -0.060] | <0.001 |
| TF-IDF + logistic regression | TF-IDF + BERT ensemble | mimic_test | mimic_val | map | -0.085 | [-0.088, -0.083] | <0.001 |
| TF-IDF + logistic regression | TF-IDF + BERT ensemble | pmc_test | mimic_val | micro_f1 | -0.278 | [-0.319, -0.238] | <0.001 |
| TF-IDF + logistic regression | TF-IDF + BERT ensemble | pmc_test | mimic_val | recall_at_5 | -0.145 | [-0.188, -0.105] | <0.001 |
| TF-IDF + logistic regression | TF-IDF + BERT ensemble | pmc_test | mimic_val | map | -0.218 | [-0.262, -0.176] | <0.001 |
| TF-IDF + logistic regression | TF-IDF + BERT ensemble | pmc_test | pmc_dev | micro_f1 | -0.234 | [-0.277, -0.193] | <0.001 |
| TF-IDF, narrative sections | BERT chunks + label attention | mimic_test | mimic_val | micro_f1 | -0.111 | [-0.114, -0.108] | <0.001 |
| TF-IDF, narrative sections | BERT chunks + label attention | mimic_test | mimic_val | recall_at_5 | -0.079 | [-0.082, -0.076] | <0.001 |
| TF-IDF, narrative sections | BERT chunks + label attention | mimic_test | mimic_val | map | -0.117 | [-0.120, -0.114] | <0.001 |
| TF-IDF, narrative sections | BERT chunks + label attention | pmc_test | mimic_val | micro_f1 | -0.216 | [-0.262, -0.171] | <0.001 |
| TF-IDF, narrative sections | BERT chunks + label attention | pmc_test | mimic_val | recall_at_5 | -0.176 | [-0.218, -0.135] | <0.001 |
| TF-IDF, narrative sections | BERT chunks + label attention | pmc_test | mimic_val | map | -0.250 | [-0.299, -0.201] | <0.001 |
| TF-IDF, narrative sections | BERT chunks + label attention | pmc_test | pmc_dev | micro_f1 | -0.236 | [-0.285, -0.189] | <0.001 |
| TF-IDF, narrative sections | BERT, narrative sections | mimic_test | mimic_val | micro_f1 | -0.102 | [-0.105, -0.099] | <0.001 |
| TF-IDF, narrative sections | BERT, narrative sections | mimic_test | mimic_val | recall_at_5 | -0.071 | [-0.074, -0.069] | <0.001 |
| TF-IDF, narrative sections | BERT, narrative sections | mimic_test | mimic_val | map | -0.105 | [-0.108, -0.101] | <0.001 |
| TF-IDF, narrative sections | BERT, narrative sections | pmc_test | mimic_val | micro_f1 | -0.217 | [-0.263, -0.173] | <0.001 |
| TF-IDF, narrative sections | BERT, narrative sections | pmc_test | mimic_val | recall_at_5 | -0.186 | [-0.229, -0.143] | <0.001 |
| TF-IDF, narrative sections | BERT, narrative sections | pmc_test | mimic_val | map | -0.266 | [-0.314, -0.217] | <0.001 |
| TF-IDF, narrative sections | BERT, narrative sections | pmc_test | pmc_dev | micro_f1 | -0.248 | [-0.298, -0.198] | <0.001 |
| TF-IDF, narrative sections | TF-IDF + BERT ensemble | mimic_test | mimic_val | micro_f1 | -0.106 | [-0.109, -0.104] | <0.001 |
| TF-IDF, narrative sections | TF-IDF + BERT ensemble | mimic_test | mimic_val | recall_at_5 | -0.074 | [-0.077, -0.072] | <0.001 |
| TF-IDF, narrative sections | TF-IDF + BERT ensemble | mimic_test | mimic_val | map | -0.110 | [-0.113, -0.107] | <0.001 |
| TF-IDF, narrative sections | TF-IDF + BERT ensemble | pmc_test | mimic_val | micro_f1 | -0.243 | [-0.286, -0.202] | <0.001 |
| TF-IDF, narrative sections | TF-IDF + BERT ensemble | pmc_test | mimic_val | recall_at_5 | -0.163 | [-0.203, -0.124] | <0.001 |
| TF-IDF, narrative sections | TF-IDF + BERT ensemble | pmc_test | mimic_val | map | -0.226 | [-0.269, -0.183] | <0.001 |
| TF-IDF, narrative sections | TF-IDF + BERT ensemble | pmc_test | pmc_dev | micro_f1 | -0.246 | [-0.292, -0.202] | <0.001 |
| BERT chunks + label attention | BERT, narrative sections | mimic_test | mimic_val | micro_f1 | +0.009 | [+0.007, +0.011] | <0.001 |
| BERT chunks + label attention | BERT, narrative sections | mimic_test | mimic_val | recall_at_5 | +0.008 | [+0.006, +0.009] | <0.001 |
| BERT chunks + label attention | BERT, narrative sections | mimic_test | mimic_val | map | +0.012 | [+0.010, +0.014] | <0.001 |
| BERT chunks + label attention | BERT, narrative sections | pmc_test | mimic_val | micro_f1 | -0.001 | [-0.025, +0.021] | 0.927 |
| BERT chunks + label attention | BERT, narrative sections | pmc_test | mimic_val | recall_at_5 | -0.010 | [-0.030, +0.010] | 0.369 |
| BERT chunks + label attention | BERT, narrative sections | pmc_test | mimic_val | map | -0.015 | [-0.041, +0.009] | 0.230 |
| BERT chunks + label attention | BERT, narrative sections | pmc_test | pmc_dev | micro_f1 | -0.012 | [-0.036, +0.011] | 0.335 |
| BERT chunks + label attention | TF-IDF + BERT ensemble | mimic_test | mimic_val | micro_f1 | +0.004 | [+0.003, +0.006] | <0.001 |
| BERT chunks + label attention | TF-IDF + BERT ensemble | mimic_test | mimic_val | recall_at_5 | +0.005 | [+0.003, +0.007] | <0.001 |
| BERT chunks + label attention | TF-IDF + BERT ensemble | mimic_test | mimic_val | map | +0.007 | [+0.005, +0.009] | <0.001 |
| BERT chunks + label attention | TF-IDF + BERT ensemble | pmc_test | mimic_val | micro_f1 | -0.027 | [-0.053, -0.001] | 0.041 |
| BERT chunks + label attention | TF-IDF + BERT ensemble | pmc_test | mimic_val | recall_at_5 | +0.013 | [-0.010, +0.035] | 0.333 |
| BERT chunks + label attention | TF-IDF + BERT ensemble | pmc_test | mimic_val | map | +0.024 | [-0.002, +0.052] | 0.077 |
| BERT chunks + label attention | TF-IDF + BERT ensemble | pmc_test | pmc_dev | micro_f1 | -0.010 | [-0.035, +0.014] | 0.404 |
| BERT, narrative sections | TF-IDF + BERT ensemble | mimic_test | mimic_val | micro_f1 | -0.005 | [-0.007, -0.003] | <0.001 |
| BERT, narrative sections | TF-IDF + BERT ensemble | mimic_test | mimic_val | recall_at_5 | -0.003 | [-0.005, -0.001] | 0.007 |
| BERT, narrative sections | TF-IDF + BERT ensemble | mimic_test | mimic_val | map | -0.005 | [-0.008, -0.003] | <0.001 |
| BERT, narrative sections | TF-IDF + BERT ensemble | pmc_test | mimic_val | micro_f1 | -0.026 | [-0.054, +0.003] | 0.085 |
| BERT, narrative sections | TF-IDF + BERT ensemble | pmc_test | mimic_val | recall_at_5 | +0.023 | [-0.003, +0.046] | 0.098 |
| BERT, narrative sections | TF-IDF + BERT ensemble | pmc_test | mimic_val | map | +0.040 | [+0.009, +0.072] | 0.012 |
| BERT, narrative sections | TF-IDF + BERT ensemble | pmc_test | pmc_dev | micro_f1 | +0.001 | [-0.028, +0.031] | 0.929 |
