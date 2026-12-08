# Calibration and selective matching

The calibration module supports temperature scaling on raw binary logits and isotonic regression on raw model scores. Both are fitted on a held-out calibration population and can save their parameters with dataset/configuration provenance.

Calibration evaluation reports Brier score, log loss, expected calibration error and reliability-bin data.

The selective policy returns one of three decisions:

- `automatic_match`
- `manual_review`
- `reject`

The match and reject thresholds are selected using validation or calibration predictions. The threshold utility accepts explicit false-positive, false-negative and review costs; these are experimental assumptions, not business costs. The risk-coverage output reports error rate, false positives, false negatives and review rate as the automatic-decision coverage changes.

Final test labels must not be used to fit a calibrator or select thresholds.
