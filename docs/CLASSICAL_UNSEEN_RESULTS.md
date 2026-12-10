# Classical WDC Products unseen baseline results

**Status: COMPLETE for the nine approved unseen configurations only.** This does not complete the 27-cell evaluation design.

- Canonical matrix workflow: [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515), source revision `48f98111814156afd970c16333fa89bbcba517a1`.
- Final aggregate artifact: `16307568445` (ZIP SHA-256 `fcb3d7067d4582c62c26d51388b27b5e3593c48b5a94c4ad3a820ebe45e3b716`).
- Matrix signature: `65c4ad6e2a08e73462ace5954c7f97c3a959a8511cfb8555d8800f2827d7eac0`.
- Seeds: 42, 123, 2026. Each test split contains 4,500 pairs (500 positive, 4,000 negative).
- 9/9 unseen configs completed; 18 seen/half-seen configs blocked; 27-cell full matrix not complete.

## Scope and scientific safeguards

Only 20/50/80% × small/medium/large unseen configurations are scored. Predictive inputs are brand, title and description only. IDs, labels, split/source metadata, hard-negative flags, price and currency are excluded. Model/vocabulary fitting is train-only. Candidate/model selection, early stopping, calibration and thresholds are validation-only. Test is opened only after the model and policy are frozen. No test tuning or champion selection is performed.

## Held-out test population dependence

Each development-size trio at a given corner-case percentage shares the same exact held-out test partition and ordered pair-ID/label population. These are paired configuration comparisons; nine configurations are not nine independent test samples. Do not pool the nine cells as independent observations. Three seeds provide descriptive variability only and do not support statistical significance claims.

| Paired group | Cells sharing the population | Test partition SHA-256 | Ordered pair-ID/label SHA-256 |
|---|---|---|---|
| 20% | 20_small, 20_medium, 20_large | `dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8` | `d2a89013281ce13e2d9e461ec3a1b0cd6925c42749eb95ac9c465a6ec5f1c6ee` |
| 50% | 50_small, 50_medium, 50_large | `b928d8c5dfe87b6e5a3791387adfa4cb2553bfadaa27340a90521c923825413e` | `4d3ecb4a6e892f49ec6a9cd5094b33e603a2600617112d54ccd8819074baeee2` |
| 80% | 80_small, 80_medium, 80_large | `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297` | `5eb2cf3340d7804d4eb303605952ba855d53246f8279aa1f42a77756e943b86a` |

## Learned baseline per-cell, per-seed scorecard

Test metrics below are computed at validation-selected thresholds. F1, average precision (AP) and ROC-AUC are test metrics. Validation F1 is shown to make the validation-selected operating point visible.

| Cell | Model | Seed | Precision | Recall | Test F1 | Test AP | Test ROC-AUC | Validation F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20_small_unseen | word_tfidf | 42 | 0.2227 | 0.7640 | 0.3449 | 0.2674 | 0.7824 | 0.5799 |
| 20_small_unseen | word_tfidf | 123 | 0.2227 | 0.7640 | 0.3449 | 0.2674 | 0.7824 | 0.5799 |
| 20_small_unseen | word_tfidf | 2026 | 0.2227 | 0.7640 | 0.3449 | 0.2674 | 0.7824 | 0.5799 |
| 20_small_unseen | character_tfidf | 42 | 0.2395 | 0.8080 | 0.3695 | 0.3308 | 0.8285 | 0.5844 |
| 20_small_unseen | character_tfidf | 123 | 0.2395 | 0.8080 | 0.3695 | 0.3308 | 0.8285 | 0.5844 |
| 20_small_unseen | character_tfidf | 2026 | 0.2395 | 0.8080 | 0.3695 | 0.3308 | 0.8285 | 0.5844 |
| 20_small_unseen | magellan_random_forest | 42 | 0.3514 | 0.7260 | 0.4736 | 0.5109 | 0.8819 | 0.5858 |
| 20_small_unseen | magellan_random_forest | 123 | 0.3854 | 0.7200 | 0.5021 | 0.5177 | 0.8842 | 0.5821 |
| 20_small_unseen | magellan_random_forest | 2026 | 0.2961 | 0.8380 | 0.4376 | 0.5075 | 0.8835 | 0.5817 |
| 20_small_unseen | xgboost | 42 | 0.3559 | 0.7480 | 0.4823 | 0.5344 | 0.8829 | 0.5995 |
| 20_small_unseen | xgboost | 123 | 0.3462 | 0.7000 | 0.4633 | 0.5141 | 0.8761 | 0.5967 |
| 20_small_unseen | xgboost | 2026 | 0.3615 | 0.6840 | 0.4730 | 0.4953 | 0.8744 | 0.5894 |
| 20_medium_unseen | word_tfidf | 42 | 0.2506 | 0.6100 | 0.3553 | 0.2694 | 0.7779 | 0.5176 |
| 20_medium_unseen | word_tfidf | 123 | 0.2506 | 0.6100 | 0.3553 | 0.2694 | 0.7779 | 0.5176 |
| 20_medium_unseen | word_tfidf | 2026 | 0.2506 | 0.6100 | 0.3553 | 0.2694 | 0.7779 | 0.5176 |
| 20_medium_unseen | character_tfidf | 42 | 0.2864 | 0.6300 | 0.3937 | 0.3316 | 0.8259 | 0.4992 |
| 20_medium_unseen | character_tfidf | 123 | 0.2864 | 0.6300 | 0.3937 | 0.3316 | 0.8259 | 0.4992 |
| 20_medium_unseen | character_tfidf | 2026 | 0.2864 | 0.6300 | 0.3937 | 0.3316 | 0.8259 | 0.4992 |
| 20_medium_unseen | magellan_random_forest | 42 | 0.4630 | 0.5760 | 0.5134 | 0.5414 | 0.8889 | 0.5199 |
| 20_medium_unseen | magellan_random_forest | 123 | 0.4829 | 0.5380 | 0.5090 | 0.5404 | 0.8892 | 0.5238 |
| 20_medium_unseen | magellan_random_forest | 2026 | 0.4938 | 0.5560 | 0.5230 | 0.5588 | 0.8935 | 0.5219 |
| 20_medium_unseen | xgboost | 42 | 0.4021 | 0.6740 | 0.5037 | 0.5365 | 0.8870 | 0.5249 |
| 20_medium_unseen | xgboost | 123 | 0.4785 | 0.6240 | 0.5417 | 0.5734 | 0.8935 | 0.5185 |
| 20_medium_unseen | xgboost | 2026 | 0.4018 | 0.6380 | 0.4930 | 0.5216 | 0.8825 | 0.5172 |
| 20_large_unseen | word_tfidf | 42 | 0.2517 | 0.5880 | 0.3525 | 0.2737 | 0.7855 | 0.4995 |
| 20_large_unseen | word_tfidf | 123 | 0.2517 | 0.5880 | 0.3525 | 0.2737 | 0.7855 | 0.4995 |
| 20_large_unseen | word_tfidf | 2026 | 0.2517 | 0.5880 | 0.3525 | 0.2737 | 0.7855 | 0.4995 |
| 20_large_unseen | character_tfidf | 42 | 0.3013 | 0.5580 | 0.3913 | 0.3375 | 0.8302 | 0.4604 |
| 20_large_unseen | character_tfidf | 123 | 0.3013 | 0.5580 | 0.3913 | 0.3375 | 0.8302 | 0.4604 |
| 20_large_unseen | character_tfidf | 2026 | 0.3013 | 0.5580 | 0.3913 | 0.3375 | 0.8302 | 0.4604 |
| 20_large_unseen | magellan_random_forest | 42 | 0.4673 | 0.5720 | 0.5144 | 0.5392 | 0.8915 | 0.4886 |
| 20_large_unseen | magellan_random_forest | 123 | 0.4924 | 0.5180 | 0.5049 | 0.5586 | 0.8946 | 0.4824 |
| 20_large_unseen | magellan_random_forest | 2026 | 0.4965 | 0.5640 | 0.5281 | 0.5586 | 0.8955 | 0.4839 |
| 20_large_unseen | xgboost | 42 | 0.4929 | 0.6280 | 0.5523 | 0.5830 | 0.8982 | 0.4876 |
| 20_large_unseen | xgboost | 123 | 0.5118 | 0.6060 | 0.5549 | 0.5729 | 0.8988 | 0.4883 |
| 20_large_unseen | xgboost | 2026 | 0.5416 | 0.5340 | 0.5378 | 0.5716 | 0.8991 | 0.4859 |
| 50_small_unseen | word_tfidf | 42 | 0.2069 | 0.7300 | 0.3224 | 0.2295 | 0.7469 | 0.5652 |
| 50_small_unseen | word_tfidf | 123 | 0.2069 | 0.7300 | 0.3224 | 0.2295 | 0.7469 | 0.5652 |
| 50_small_unseen | word_tfidf | 2026 | 0.2069 | 0.7300 | 0.3224 | 0.2295 | 0.7469 | 0.5652 |
| 50_small_unseen | character_tfidf | 42 | 0.2194 | 0.8540 | 0.3491 | 0.2723 | 0.8041 | 0.5668 |
| 50_small_unseen | character_tfidf | 123 | 0.2194 | 0.8540 | 0.3491 | 0.2723 | 0.8041 | 0.5668 |
| 50_small_unseen | character_tfidf | 2026 | 0.2194 | 0.8540 | 0.3491 | 0.2723 | 0.8041 | 0.5668 |
| 50_small_unseen | magellan_random_forest | 42 | 0.2863 | 0.7620 | 0.4162 | 0.4082 | 0.8609 | 0.6106 |
| 50_small_unseen | magellan_random_forest | 123 | 0.3039 | 0.7300 | 0.4292 | 0.4146 | 0.8611 | 0.6147 |
| 50_small_unseen | magellan_random_forest | 2026 | 0.2829 | 0.7700 | 0.4138 | 0.4108 | 0.8603 | 0.6046 |
| 50_small_unseen | xgboost | 42 | 0.3373 | 0.6880 | 0.4526 | 0.4466 | 0.8637 | 0.6150 |
| 50_small_unseen | xgboost | 123 | 0.3130 | 0.7300 | 0.4382 | 0.4574 | 0.8641 | 0.6178 |
| 50_small_unseen | xgboost | 2026 | 0.2658 | 0.7320 | 0.3900 | 0.4219 | 0.8499 | 0.6099 |
| 50_medium_unseen | word_tfidf | 42 | 0.2163 | 0.5680 | 0.3133 | 0.2213 | 0.7418 | 0.4966 |
| 50_medium_unseen | word_tfidf | 123 | 0.2163 | 0.5680 | 0.3133 | 0.2213 | 0.7418 | 0.4966 |
| 50_medium_unseen | word_tfidf | 2026 | 0.2163 | 0.5680 | 0.3133 | 0.2213 | 0.7418 | 0.4966 |
| 50_medium_unseen | character_tfidf | 42 | 0.2529 | 0.6480 | 0.3638 | 0.2658 | 0.8035 | 0.4707 |
| 50_medium_unseen | character_tfidf | 123 | 0.2529 | 0.6480 | 0.3638 | 0.2658 | 0.8035 | 0.4707 |
| 50_medium_unseen | character_tfidf | 2026 | 0.2529 | 0.6480 | 0.3638 | 0.2658 | 0.8035 | 0.4707 |
| 50_medium_unseen | magellan_random_forest | 42 | 0.3866 | 0.6100 | 0.4732 | 0.4452 | 0.8714 | 0.5150 |
| 50_medium_unseen | magellan_random_forest | 123 | 0.3938 | 0.6080 | 0.4780 | 0.4407 | 0.8704 | 0.5104 |
| 50_medium_unseen | magellan_random_forest | 2026 | 0.3645 | 0.6480 | 0.4665 | 0.4449 | 0.8687 | 0.5123 |
| 50_medium_unseen | xgboost | 42 | 0.4075 | 0.5680 | 0.4745 | 0.4632 | 0.8688 | 0.5239 |
| 50_medium_unseen | xgboost | 123 | 0.4048 | 0.5780 | 0.4761 | 0.4643 | 0.8686 | 0.5259 |
| 50_medium_unseen | xgboost | 2026 | 0.3606 | 0.6440 | 0.4623 | 0.4639 | 0.8672 | 0.5233 |
| 50_large_unseen | word_tfidf | 42 | 0.2273 | 0.5560 | 0.3227 | 0.2234 | 0.7454 | 0.4664 |
| 50_large_unseen | word_tfidf | 123 | 0.2273 | 0.5560 | 0.3227 | 0.2234 | 0.7454 | 0.4664 |
| 50_large_unseen | word_tfidf | 2026 | 0.2273 | 0.5560 | 0.3227 | 0.2234 | 0.7454 | 0.4664 |
| 50_large_unseen | character_tfidf | 42 | 0.2586 | 0.6480 | 0.3697 | 0.2642 | 0.8039 | 0.4314 |
| 50_large_unseen | character_tfidf | 123 | 0.2586 | 0.6480 | 0.3697 | 0.2642 | 0.8039 | 0.4314 |
| 50_large_unseen | character_tfidf | 2026 | 0.2586 | 0.6480 | 0.3697 | 0.2642 | 0.8039 | 0.4314 |
| 50_large_unseen | magellan_random_forest | 42 | 0.4442 | 0.4860 | 0.4642 | 0.4430 | 0.8671 | 0.4843 |
| 50_large_unseen | magellan_random_forest | 123 | 0.4083 | 0.5120 | 0.4543 | 0.4345 | 0.8608 | 0.4818 |
| 50_large_unseen | magellan_random_forest | 2026 | 0.4192 | 0.5140 | 0.4618 | 0.4439 | 0.8673 | 0.4841 |
| 50_large_unseen | xgboost | 42 | 0.4377 | 0.5620 | 0.4921 | 0.4858 | 0.8761 | 0.4992 |
| 50_large_unseen | xgboost | 123 | 0.4501 | 0.5320 | 0.4876 | 0.4857 | 0.8754 | 0.5022 |
| 50_large_unseen | xgboost | 2026 | 0.4821 | 0.4840 | 0.4830 | 0.4856 | 0.8749 | 0.4962 |
| 80_small_unseen | word_tfidf | 42 | 0.1745 | 0.8880 | 0.2917 | 0.1941 | 0.7151 | 0.5412 |
| 80_small_unseen | word_tfidf | 123 | 0.1745 | 0.8880 | 0.2917 | 0.1941 | 0.7151 | 0.5412 |
| 80_small_unseen | word_tfidf | 2026 | 0.1745 | 0.8880 | 0.2917 | 0.1941 | 0.7151 | 0.5412 |
| 80_small_unseen | character_tfidf | 42 | 0.1853 | 0.9660 | 0.3110 | 0.2249 | 0.7697 | 0.5393 |
| 80_small_unseen | character_tfidf | 123 | 0.1853 | 0.9660 | 0.3110 | 0.2249 | 0.7697 | 0.5393 |
| 80_small_unseen | character_tfidf | 2026 | 0.1853 | 0.9660 | 0.3110 | 0.2249 | 0.7697 | 0.5393 |
| 80_small_unseen | magellan_random_forest | 42 | 0.2514 | 0.6980 | 0.3697 | 0.3228 | 0.8169 | 0.5680 |
| 80_small_unseen | magellan_random_forest | 123 | 0.2712 | 0.6520 | 0.3831 | 0.3252 | 0.8188 | 0.5753 |
| 80_small_unseen | magellan_random_forest | 2026 | 0.2577 | 0.7160 | 0.3790 | 0.3167 | 0.8180 | 0.5686 |
| 80_small_unseen | xgboost | 42 | 0.2395 | 0.7440 | 0.3624 | 0.3262 | 0.8120 | 0.5702 |
| 80_small_unseen | xgboost | 123 | 0.2209 | 0.8420 | 0.3500 | 0.3286 | 0.8159 | 0.5671 |
| 80_small_unseen | xgboost | 2026 | 0.2397 | 0.8180 | 0.3708 | 0.3319 | 0.8180 | 0.5722 |
| 80_medium_unseen | word_tfidf | 42 | 0.1855 | 0.7160 | 0.2947 | 0.1903 | 0.7129 | 0.3941 |
| 80_medium_unseen | word_tfidf | 123 | 0.1855 | 0.7160 | 0.2947 | 0.1903 | 0.7129 | 0.3941 |
| 80_medium_unseen | word_tfidf | 2026 | 0.1855 | 0.7160 | 0.2947 | 0.1903 | 0.7129 | 0.3941 |
| 80_medium_unseen | character_tfidf | 42 | 0.2067 | 0.8500 | 0.3326 | 0.2230 | 0.7684 | 0.3973 |
| 80_medium_unseen | character_tfidf | 123 | 0.2067 | 0.8500 | 0.3326 | 0.2230 | 0.7684 | 0.3973 |
| 80_medium_unseen | character_tfidf | 2026 | 0.2067 | 0.8500 | 0.3326 | 0.2230 | 0.7684 | 0.3973 |
| 80_medium_unseen | magellan_random_forest | 42 | 0.2878 | 0.6620 | 0.4012 | 0.3827 | 0.8367 | 0.4615 |
| 80_medium_unseen | magellan_random_forest | 123 | 0.2954 | 0.6280 | 0.4018 | 0.3839 | 0.8363 | 0.4563 |
| 80_medium_unseen | magellan_random_forest | 2026 | 0.2881 | 0.6460 | 0.3985 | 0.3871 | 0.8359 | 0.4577 |
| 80_medium_unseen | xgboost | 42 | 0.3247 | 0.5760 | 0.4153 | 0.3929 | 0.8417 | 0.4730 |
| 80_medium_unseen | xgboost | 123 | 0.3302 | 0.5600 | 0.4154 | 0.3938 | 0.8434 | 0.4708 |
| 80_medium_unseen | xgboost | 2026 | 0.3223 | 0.6060 | 0.4208 | 0.3939 | 0.8442 | 0.4720 |
| 80_large_unseen | word_tfidf | 42 | 0.1935 | 0.5700 | 0.2889 | 0.1801 | 0.6977 | 0.3539 |
| 80_large_unseen | word_tfidf | 123 | 0.1935 | 0.5700 | 0.2889 | 0.1801 | 0.6977 | 0.3539 |
| 80_large_unseen | word_tfidf | 2026 | 0.1935 | 0.5700 | 0.2889 | 0.1801 | 0.6977 | 0.3539 |
| 80_large_unseen | character_tfidf | 42 | 0.2191 | 0.6520 | 0.3280 | 0.2213 | 0.7641 | 0.3262 |
| 80_large_unseen | character_tfidf | 123 | 0.2191 | 0.6520 | 0.3280 | 0.2213 | 0.7641 | 0.3262 |
| 80_large_unseen | character_tfidf | 2026 | 0.2191 | 0.6520 | 0.3280 | 0.2213 | 0.7641 | 0.3262 |
| 80_large_unseen | magellan_random_forest | 42 | 0.3580 | 0.5120 | 0.4214 | 0.3633 | 0.8403 | 0.4363 |
| 80_large_unseen | magellan_random_forest | 123 | 0.3494 | 0.5640 | 0.4315 | 0.3779 | 0.8465 | 0.4415 |
| 80_large_unseen | magellan_random_forest | 2026 | 0.3672 | 0.5640 | 0.4448 | 0.3741 | 0.8458 | 0.4390 |
| 80_large_unseen | xgboost | 42 | 0.3569 | 0.5560 | 0.4347 | 0.3960 | 0.8513 | 0.4532 |
| 80_large_unseen | xgboost | 123 | 0.3516 | 0.5400 | 0.4259 | 0.4000 | 0.8520 | 0.4486 |
| 80_large_unseen | xgboost | 2026 | 0.3688 | 0.5060 | 0.4266 | 0.3947 | 0.8508 | 0.4538 |

## Deterministic exact-rule scorecard

Exact rules are one deterministic run per cell; there is no seed dimension.

| Cell | Rule | Precision | Recall | F1 | AP | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| 20_small_unseen | brand | 0.2091 | 0.1100 | 0.1442 | 0.1219 | 0.5290 |
| 20_small_unseen | brand_and_title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 20_small_unseen | model_number | 0.7340 | 0.1380 | 0.2323 | 0.1971 | 0.5659 |
| 20_small_unseen | title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 20_medium_unseen | brand | 0.2091 | 0.1100 | 0.1442 | 0.1219 | 0.5290 |
| 20_medium_unseen | brand_and_title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 20_medium_unseen | model_number | 0.7340 | 0.1380 | 0.2323 | 0.1971 | 0.5659 |
| 20_medium_unseen | title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 20_large_unseen | brand | 0.2091 | 0.1100 | 0.1442 | 0.1219 | 0.5290 |
| 20_large_unseen | brand_and_title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 20_large_unseen | model_number | 0.7340 | 0.1380 | 0.2323 | 0.1971 | 0.5659 |
| 20_large_unseen | title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 50_small_unseen | brand | 0.1984 | 0.0980 | 0.1312 | 0.1197 | 0.5242 |
| 50_small_unseen | brand_and_title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 50_small_unseen | model_number | 0.4959 | 0.1220 | 0.1958 | 0.1581 | 0.5533 |
| 50_small_unseen | title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 50_medium_unseen | brand | 0.1984 | 0.0980 | 0.1312 | 0.1197 | 0.5242 |
| 50_medium_unseen | brand_and_title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 50_medium_unseen | model_number | 0.4959 | 0.1220 | 0.1958 | 0.1581 | 0.5533 |
| 50_medium_unseen | title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 50_large_unseen | brand | 0.1984 | 0.0980 | 0.1312 | 0.1197 | 0.5242 |
| 50_large_unseen | brand_and_title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 50_large_unseen | model_number | 0.4959 | 0.1220 | 0.1958 | 0.1581 | 0.5533 |
| 50_large_unseen | title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 80_small_unseen | brand | 0.1880 | 0.0940 | 0.1253 | 0.1183 | 0.5216 |
| 80_small_unseen | brand_and_title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 80_small_unseen | model_number | 0.3511 | 0.0920 | 0.1458 | 0.1332 | 0.5354 |
| 80_small_unseen | title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 80_medium_unseen | brand | 0.1880 | 0.0940 | 0.1253 | 0.1183 | 0.5216 |
| 80_medium_unseen | brand_and_title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 80_medium_unseen | model_number | 0.3511 | 0.0920 | 0.1458 | 0.1332 | 0.5354 |
| 80_medium_unseen | title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 80_large_unseen | brand | 0.1880 | 0.0940 | 0.1253 | 0.1183 | 0.5216 |
| 80_large_unseen | brand_and_title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |
| 80_large_unseen | model_number | 0.3511 | 0.0920 | 0.1458 | 0.1332 | 0.5354 |
| 80_large_unseen | title | 0.0000 | 0.0000 | 0.0000 | 0.1111 | 0.5000 |

## Independent artifact audit

All nine per-cell artifacts were independently audited by Account 1. Each ZIP passed GitHub artifact SHA-256 and ZIP CRC verification, duplicate and unsafe-member checks, exact 216-member/215-payload inventory, canonical manifest self-digest checks, per-file size/hash checks, run/result/progress identity, source and split provenance pins, approved model/seed/rule inventory, 16 prediction bundles, ordered pair/label consistency, threshold validation and test-prediction consistency, and recomputation of held-out confusion metrics, F1, AP and ROC-AUC. Manifest `artifact_signature` is a canonical SHA-256 self-digest, not a cryptographic signature.

| Cell | Artifact ID | ZIP bytes | ZIP SHA-256 | Status |
|---|---:|---:|---|---|
| 20_small_unseen | 16284015614 | 30,182,824 | `39646a55d56ca9f0fe72c35eab8eeb7da8639baa8eb75da0429a20d38ab6bc28` | PASS |
| 20_medium_unseen | 16283319000 | 48,217,583 | `eb12287a7945fea8f69396dec110fa643f7b8c2816797c21840866c430039e57` | PASS |
| 20_large_unseen | 16292867942 | 114,552,193 | `cb639dee610e9964377f16033c7c9b6b4318f631bae071e1badafcb0674804fd` | PASS |
| 50_small_unseen | 16289254282 | 35,637,035 | `3fad35cebcd57e971e149c3374bd776da24aeae5618d29106fd7a1e183a8063d` | PASS |
| 50_medium_unseen | 16291804230 | 49,018,306 | `eb25271f0756f38484adadebe838855c42b0f1e0aecbf57c83e9e4b55ea013e9` | PASS |
| 50_large_unseen | 16304121793 | 122,983,913 | `587197b5b848f873229b9c41a2e90ec98ddf553cc9af6d79c63397668580afea` | PASS |
| 80_small_unseen | 16299090953 | 40,479,891 | `bcbc75e573a5358303bfabe919a277975960bac143eceb0583a33bf08b18298d` | PASS |
| 80_medium_unseen | 16303595902 | 53,246,268 | `090088abf52c61c574bdeb802de27fbc1e06eb80df3fcfe9817b1b36d8a8e975` | PASS |
| 80_large_unseen | 16309785189 | 129,797,124 | `00048785e267afacd7ea7f6ec29888ee8f1b840b5f88ecbba24768f4ab8af0a6` | PASS |

## Source and partition provenance

Source reference: WDC source-integrity investigation workflow `48144220917`, artifact `16207807777` (`wdc-pairwise-investigation-40`), SHA-256 `ae7aa744894768a31c1123e071694f3ce756233bcd390ee60d203fb3070237bc`. Archive pins are 20pair 20,500,888 bytes / `7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25`; 50pair 22,112,083 bytes / `57fca0c66bd1d7a09298dfb5df4ed6428251487517e9cfbce209aad99388359d`; 80pair 21,985,075 bytes / `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`.

**Provenance limitation:** the original source archive ZIP bytes were not independently re-downloaded and rehashed during this cell artifact audit. The archive digests and byte sizes are cross-checked to the separate source-integrity artifact and each cell’s pinned provenance; they are provenance digests, not publisher-authenticated signatures.

## Interpretation and limitations

The scorecard is descriptive. Learned model results show development-size and model-family differences, but the shared paired test populations and only three seeds prevent independent-sample or significance interpretations. Exact rules are deterministic baselines. Thresholds and model selection are validation-only; test metrics are final descriptive evaluation, not tuning objectives. The 18 seen/half-seen configurations remain blocked because of original source overlap. No scores are reported for them, and no source data was filtered or relabelled to make them eligible.

## Reproduction and evidence files

Use the canonical workflow [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515). The aggregate artifact `16307568445` contains the detailed generated report, matrix manifest, and separate JSON outputs for exact rules, word TF-IDF, character TF-IDF, Magellan Random Forest and XGBoost. The aggregate reports 9/9 selected variants, no missing/invalid variants, and `full_matrix_complete=false` for the 27-cell definition.