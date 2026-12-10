# Controlled DistilBERT vs RoBERTa cross-encoder comparison

**Evidence status:** model training and the single held-out unseen evaluation were completed by the recorded comparison run. The original Actions job failed after it wrote the machine-readable summary and pair predictions, during Markdown rendering. This report is regenerated from the verified stored evidence; no model training or held-out scoring is performed by the recovery path.

## Research question

Does RoBERTa improve product matching under unseen-entity generalisation enough to justify its additional parameter, storage, training and inference cost compared with DistilBERT? The comparison is descriptive and does not assume either backbone is superior.

## Approved benchmark and source integrity

- Dataset: WDC Products pairwise, 80% corner-case, small development, unseen evaluation.
- Official archive SHA-256: b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a
- Archive bytes: 21985075; ZIP CRC verification: passed during the experiment and rechecked during artifact recovery.
- Train SHA-256: 1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6
- Validation SHA-256: 892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8
- Unseen test SHA-256: 258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297
- Observed rows: 2500 train, 2500 validation, 4500 held-out test (500 positive, 4000 negative).
- Approved Account 1 quality matrix: workflow run 48131520703, artifact 16197569805.
- Only the approved unseen configuration is included. The matrix reports no cross-split offer/pair overlap and no development-entity membership in the unseen test population.

## Controlled model protocol

- DistilBERT: distilbert-base-uncased at immutable revision 12040accade4e8a0f71eabdb258fecc2e7e948be.
- RoBERTa: FacebookAI/roberta-base at immutable revision e2da8e2f811d1448a5b465c236feacd80ffbac7b.
- Both use the same TransformerPairwiseScorer, sequence-pair input contract, masked-mean sequence pooling and one-logit binary classifier. Only the pretrained backbone and its native tokenizer differ.
- Predictive text contains brand, title and description only. Identifiers, labels, hard-negative flags, price, currency and split metadata are excluded.
- Maximum sequence length: 128; batch size: 16; pooling: mean.
- Training seed: 42; optimizer: AdamW; learning rate: 2e-05; weight decay: 0.01; epoch limit: 2; patience: 1; gradient clip: 1.0.
- Checkpoint selection metric: validation PR-AUC. Temperature calibration and decision policy selection are fit on validation only. Decision costs: FP 5.0, FN 1.0, review 0.25.
- Each policy was frozen before the unseen test partition was opened. Test outcomes are not used to choose the backbone, checkpoint, calibration, thresholds or a hybrid architecture.

## Validation evidence and frozen policies

| Model | Best epoch | Epochs | Precision | Recall | F1 | PR-AUC | ROC-AUC | Brier | Log loss | ECE | Temperature | Match threshold | Reject threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| distilbert | 2 | 2 | 0.4303 | 0.8640 | 0.5745 | 0.5211 | 0.8491 | 0.1667 | 0.4901 | 0.1974 | 1.0427 | 1.0000 | 0.5082 |
| roberta | 2 | 2 | 0.6140 | 0.7540 | 0.6768 | 0.6740 | 0.9074 | 0.0987 | 0.3153 | 0.0397 | 1.6932 | 0.8449 | 0.1613 |

Validation PR-AUC/ROC-AUC come from the best checkpoint's validation history. Validation Brier, log loss and ECE describe the validation probabilities after the model-specific temperature scaler. The thresholds in the same row were selected from validation probabilities and validation labels only.

## Held-out unseen test metrics

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Brier | Log loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| distilbert | 0.0000 | 0.0000 | 0.0000 | 0.3648 | 0.8401 | 0.2015 | 0.5743 | 0.3090 |
| roberta | 0.0000 | 0.0000 | 0.0000 | 0.5097 | 0.9049 | 0.0851 | 0.2734 | 0.0916 |

Test PR-AUC is average precision. Precision, recall and F1 use each model's frozen validation-selected match threshold. Calibration metrics are computed on held-out probabilities from the validation-fitted temperature scaler.

### Confusion matrices and selective decision rates

| Model | TN | FP | FN | TP | Automatic match | Manual review | Reject |
|---|---:|---:|---:|---:|---:|---:|---:|
| distilbert | 4000 | 0 | 500 | 0 | 0.0% | 41.4% | 58.6% |
| roberta | 4000 | 0 | 500 | 0 | 0.0% | 27.2% | 72.8% |

**Operating-point limitation:** Both models produced zero automatic matches and zero true positives at their frozen validation-selected match thresholds, missing all 500 positive test pairs. This does not contradict the nonzero PR-AUC/ROC-AUC: the models rank some pairs usefully, but the chosen match policies did not convert any unseen positives into automatically accepted matches. The policies were not retuned on test. The review/reject proportions and risk-coverage curves describe alternative coverage trade-offs; they do not authorize post-hoc threshold changes.

### Hard-negative and random-negative errors

| Model | Negative stratum | Pairs | False positives | False-positive rate |
|---|---|---:|---:|---:|
| distilbert | hard negative | 3000 | 0 | 0.0000 |
| distilbert | random negative | 1000 | 0 | 0.0000 |
| roberta | hard negative | 3000 | 0 | 0.0000 |
| roberta | random negative | 1000 | 0 | 0.0000 |

### Risk-coverage

Risk-coverage curves were calculated for both models from their held-out probabilities and are retained in the machine-readable comparison summary. The selected coverage checkpoints below make the trade-off visible; the complete 4,500-row curves remain in the evidence artifact.

| Model | Coverage | Accepted pairs | Risk | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| distilbert | 0.25 | 1125 | 0.0462 | 44 | 8 |
| distilbert | 0.50 | 2250 | 0.1840 | 397 | 17 |
| distilbert | 0.75 | 3375 | 0.2847 | 932 | 29 |
| distilbert | 1.00 | 4500 | 0.3349 | 1449 | 58 |
| roberta | 0.25 | 1125 | 0.0018 | 0 | 2 |
| roberta | 0.50 | 2250 | 0.0080 | 0 | 18 |
| roberta | 0.75 | 3375 | 0.0279 | 22 | 72 |
| roberta | 1.00 | 4500 | 0.1298 | 474 | 110 |

### Paired test-row bootstrap

- Repetitions: 1000 valid; seed: 2026.
- Intervals describe paired test-row sampling uncertainty, not training-seed variability. Test pairs share offer endpoints, so row bootstrap intervals may be optimistic.

| Metric | RoBERTa minus DistilBERT | 95% interval |
|---|---:|---:|
| brier_score | -0.1164 | [-0.1223, -0.1102] |
| f1 | 0.0000 | [0.0000, 0.0000] |
| log_loss | -0.3009 | [-0.3153, -0.2856] |
| pr_auc | 0.1450 | [0.1054, 0.1845] |
| precision | 0.0000 | [0.0000, 0.0000] |
| recall | 0.0000 | [0.0000, 0.0000] |
| roc_auc | 0.0649 | [0.0490, 0.0794] |

### Difficult false positives and false negatives

**distilbert — examples closest to the match threshold:**
- false_negative; hard negative=False; left: missing brand / 70mm X 120mm Tarot Card Board Game Sleeves 50ct; right: Ultra PRO / 70mm X 120mm Tarot Card Board Game Sleeves (50 ct.); p=0.8810.
- false_negative; hard negative=False; left: Manfrotto / Manfrotto MVK500190 XV Fluid Video Head with 190X Video Aluminium Tripod & Levelling Column Kit; right: Manfrotto / Manfrotto tripod kit MVK500190XV Alu Video Kit; p=0.8730.
- false_negative; hard negative=False; left: missing brand / Ernie Ball 2250 Classic Pure Nickel 11-48; right: missing brand / Ernie Ball 2250 Power Slinky Classic Rock N Roll Electric Guitar Strings 11-48; p=0.8663.
- false_negative; hard negative=False; left: missing brand / WD4004FZWX WD BLACK 4TB SATA 6GB/S 128MB 7200RPM; right: WD / WD Black 4TB SATA 3 Performance HDD/Hard Drive WD4004FZWX; p=0.8660.
- false_negative; hard negative=False; left: missing brand / Copy Rolex Datejust 31 Oystersteel 18 ct white gold M178274-0043 Pink mother-of-pearl set with diamonds Dial; right: missing brand / Replica watch Copy Rolex Datejust 31 Oystersteel 18 ct white gold M178274-0043; p=0.8659.
- false_negative; hard negative=False; left: missing brand / Replica Rolex Datejust 31 Oystersteel 18 ct yellow gold M278273-0003 Replica; right: missing brand / Copy Rolex Datejust 31 Oystersteel 18 ct yellow gold M278273-0003 Silver set with diamonds Dial; p=0.8651.
- false_negative; hard negative=False; left: Nikon / Nikkor AF-S 105mm f/2.8 G IF-ED VR Micro; right: Nikon / NikonAF-S 105mm F2.8G VR IF-ED Micro Lens; p=0.8632.
- false_negative; hard negative=False; left: missing brand / Replica watch Rolex Datejust 31 Oystersteel 18 ct yellow gold M278243-0013; right: missing brand / Copy Rolex Datejust 31 Oystersteel 18 ct yellow gold M278243-0013 Champagne-colour Dial; p=0.8620.

**roberta — examples closest to the match threshold:**
- false_negative; hard negative=False; left: missing brand / Replica watch Rolex Datejust 31 Oystersteel 18 ct yellow gold M278243-0013; right: missing brand / Copy Rolex Datejust 31 Oystersteel 18 ct yellow gold M278243-0013 Champagne-colour Dial; p=0.8341.
- false_negative; hard negative=False; left: missing brand / Replica Rolex Datejust 31 Oystersteel 18 ct yellow gold M278273-0003 Replica; right: missing brand / Copy Rolex Datejust 31 Oystersteel 18 ct yellow gold M278273-0003 Silver set with diamonds Dial; p=0.8334.
- false_negative; hard negative=False; left: missing brand / Rolex Datejust 31 Oystersteel 18 ct yellow gold M278343RBR-0019 Silver set with diamonds Dial; right: missing brand / Rolex Datejust 31 Oystersteel 18 ct yellow gold M278343RBR-0019 Replica; p=0.8316.
- false_negative; hard negative=False; left: missing brand / HIKVISION DS-2DE4A225IW-DE 2MP IP-POE MINI PTZ 25X ZOOM 50M IR; right: missing brand / Hikvision DS-2DE4A225IW-DE - network surveillance camera; p=0.8315.
- false_negative; hard negative=False; left: missing brand / Canon CLI271XL Magenta Ink Cartridge Remanufactured; right: missing brand / Canon Original CLI-271XL High Yield Magenta Ink; p=0.8300.
- false_negative; hard negative=False; left: missing brand / iPhone 7 Plus Lightning Connector Assembly, New, Fix Kit - Grey; right: missing brand / iPhone 7 Plus Lightning Connector Assembly - Gray / New / Fix Kit / Nieuw / White / New / Fix Kit / Nieuw / Black / New / Fix Kit / Nieuw / Gray / New / Part Only / Nieuw / White / New / Part Only / Nieuw / Black / New / Part Only / Nieuw; p=0.8275.
- false_negative; hard negative=False; left: missing brand / AFS 24-70 2.8VR NIKON LENS; right: missing brand / Nikon AF-S 24-70mm f2.8E ED VR; p=0.8274.
- false_negative; hard negative=False; left: missing brand / Park Tool TWS-2 Folding Torx Wrenches; right: missing brand / Park Tool TWS2C Fold Up Torx Wrench Set; p=0.8261.

These are observed model errors, not automatically assigned root-cause categories. Attribute mismatch explanations require human review of the full descriptions and context.

## Engineering cost

| Model | Parameters | Checkpoint MiB | Training minutes | Latency ms/pair | Throughput pairs/s |
|---|---:|---:|---:|---:|---:|
| distilbert | 66,363,649 | 254.1 | 22.85 | 60.476 | 16.54 |
| roberta | 124,646,401 | 480.1 | 42.39 | 121.754 | 8.21 |
- Comparison config SHA originally recorded in summary: False.
- Pair-prediction SHA originally recorded in summary: False.
- Missing historical summary hashes are reconstructed only after verifying the configuration Git blob matches the original experiment commit; pair-prediction SHA is computed directly from the downloaded artifact bytes.

Comparable per-model peak memory was not captured by the historical DistilBERT run; no per-model peak-memory claim is made.

## Provenance and checkpoint integrity

- Comparison workflow run: 48152872502.
- Experiment source branch: integration/account-4-transformer-workflow.
- Exact experiment source commit: 8d8a50f08329b6eee7532ba25ebd20f076ea34a1.
- Comparison configuration SHA-256: 1ee5a9b3e04f4bc72f614d466628b910a45febbcefaf69abfcb0decb1cae99c5.
- Held-out pair-predictions SHA-256: 59ae85230e60a7e670f78a84181b5698d79a81b23b463dc9ed7867207c99ad27.
- Official archive SHA-256: b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a.
- Train/validation/test SHA-256: 1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6 / 892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8 / 258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297.
- distilbert model identifier/revision: distilbert-base-uncased / 12040accade4e8a0f71eabdb258fecc2e7e948be.
- distilbert model-state SHA-256: a5bfa628e8dc289dfd668bd91c555307d792e901fcc653c4d46ea998dde01beb.
- distilbert checkpoint-manifest SHA-256: 2873e30a85e73e3b68c88b39ef18dacba3e4f3e5ec5c143da05d0bedb6738dcd.
- distilbert tokenizer class: DistilBertTokenizer; tokenizer file hashes: {'special_tokens_map.json': 'b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3', 'tokenizer.json': '2fc687b11de0bc1b3d8348f92e3b49ef1089a621506c7661fbf3248fcd54947e', 'tokenizer_config.json': 'a3c9410f27554c6e26af779fd147e536c6c5f9e5cb0e6b8f38ddaa25e1b0f6af', 'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'}.
- roberta model identifier/revision: FacebookAI/roberta-base / e2da8e2f811d1448a5b465c236feacd80ffbac7b.
- roberta model-state SHA-256: cf61ae926493592dbed183f894e3900b1a2ebef8d3fa23bf1939b38b0bcb6bfe.
- roberta checkpoint-manifest SHA-256: d50c8e2661bc71e84d9c5bad1c06976d821ff64db05ec863c401836d8e207b5c.
- roberta tokenizer class: RobertaTokenizerFast; tokenizer file hashes: {'merges.txt': '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5', 'special_tokens_map.json': '06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f', 'tokenizer.json': 'd483234531d1d79c2c481ff86fce604ccc0c76d5756ba570be123a8e4db8567b', 'tokenizer_config.json': '4ea8648e4067230942ac6b32dd61328675bc99ae0a9f4cc665c30a95f0f68712', 'vocab.json': 'ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e'}.
- Runtime: Python 3.11.18; PyTorch 2.6.0+cpu; Transformers 4.48.3; NumPy 2.3.5.
- Local strict checkpoint reloads were recorded as successful for both models, and the recovery audit independently rechecked every manifest file digest.
- Exact per-pair predictions, full risk-coverage curves, checkpoint files and manifests remain in the workflow artifact; the large binary artifacts are not committed to Git.

## Limitations and interpretation

- This is one matched training seed (42). Bootstrap intervals quantify test-pair sampling uncertainty only and do not establish robustness to training-seed changes.
- Pairs share offer endpoints, so pair-row bootstrap intervals may be optimistic.
- The historical DistilBERT run carried the label seen. Its train and validation hashes match the approved unseen development partitions exactly, and its original run summary records test_split_loaded=false. The old label is retained as historical metadata, not as the held-out evaluation label.
- DistilBERT is reused from its historical two-epoch run; RoBERTa is trained with the same configured training budget. The original DistilBERT artifact lacked its referenced checkpoint manifest; the comparison run generated and verified a new manifest before use.
- CPU training time and inference throughput are environment-dependent. Comparable per-model peak memory was not captured.
- These are WDC Products pairwise matching results, not the separate WDC Block candidate-generation benchmark.
- No hybrid architecture is evaluated or selected. Do not infer hybrid benefit or choose a hybrid from held-out test results.

### Decision

On this single unseen test sample, RoBERTa has higher PR-AUC and ROC-AUC, lower Brier score and log loss, and lower risk at each displayed coverage checkpoint. The paired test-row intervals for PR-AUC, ROC-AUC, Brier score and log loss do not cross zero in this run. Those intervals quantify row-resampling uncertainty only. RoBERTa also uses substantially more parameters and checkpoint storage, takes longer to train and infer, and delivers lower throughput. Both frozen match policies nevertheless produce zero automatic matches. Read these findings together: they describe this dataset/run, do not quantify training-seed variability, and do not establish general backbone superiority. No hybrid or production architecture decision is made by this experiment.
