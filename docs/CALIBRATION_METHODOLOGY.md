# Calibration and selective matching

The calibration module supports temperature scaling on raw binary logits and isotonic regression on raw model scores. Fit either calibrator using the approved validation population only, and store its parameters with dataset/configuration and source-hash provenance.

Calibration evaluation reports Brier score, log loss, expected calibration error and reliability-bin data.

The selective policy returns one of three decisions:

- `automatic_match`
- `manual_review`
- `reject`

The match and reject thresholds are selected using validation predictions only. The threshold utility accepts explicit false-positive, false-negative and review costs. These are experiment assumptions, not observed business costs. The risk-coverage output reports error rate, false positives, false negatives and review rate as automatic-decision coverage changes.

Final test labels must not be used to fit a calibrator, choose thresholds or otherwise tune the decision policy. Freeze the calibrator and policy before opening the test partition, then report test calibration and decision metrics once.

Only the nine WDC Products unseen configurations currently pass the official offer/pair split-integrity checks. Calibration experiments on seen/half-seen configurations are blocked until the source data issue is resolved.
