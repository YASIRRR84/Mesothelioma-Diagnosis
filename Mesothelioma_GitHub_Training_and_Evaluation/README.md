# Mesothelioma Histopathology Evaluation

Companion evaluation utility for the manuscript revision titled Mesothelioma Manuscript Figures Preserved Green Edits.

## Run on study predictions

Install the dependencies with python -m pip install -r requirements.txt. Supply one held-out row per patient for each model and evaluation condition. The CSV requires case_id,label,probability. Optional survival columns time,event,risk must be supplied together. Use the classification threshold fixed on validation data.

    python main.py held_out_predictions.csv --threshold THRESHOLD --out NEW_OUTPUT_FOLDER

The evaluator writes metrics.json, roc.svg and precision_recall.svg. It reports AUROC, average precision, F1, accuracy and, when follow-up is supplied, concordance and comparable-pair counts. Larger risk indicates earlier expected events. Average precision should be compared with a reported AUPRC only after confirming the integration convention.

## Manuscript coverage

The ROC and precision-recall outputs correspond to the types of analyses in Figures 8 and 9. The diagnostic and survival summaries support checks of Figures 10 and 11 and Table 3 when the matching prediction exports are supplied. For matched method comparisons, use the same patient cohort and endpoint across inputs. See MANUSCRIPT_MAP.md for the remaining inputs.

The evaluator starts after inference. Training, image preprocessing, and attribution rendering require the study pipeline and its associated files. No study predictions, images, training logs, checkpoints or manuscript are bundled. The archive and Python syntax were checked. Agreement with the manuscript figures and values remains pending.

## Repository layout

- main.py runs the evaluator.
- src/ contains the implementation.
- data/ describes the prediction CSV and has a header-only input template.
- experiments/ describes matched comparisons.
- figures/ documents the figure outputs.
- reference/ maps this repository to the green-edits manuscript.
- results/ describes the files produced by a run.
- tests/ checks the packaged source and input template.

## Train on study tiles

The included training implementation is adapted from the accompanying local method code. It requires extracted tiles and a user-supplied train/test manifest. See data/TRAINING_MANIFEST.md for the schema. Select the backbone, epoch settings and seed before running. For paper-scale cohorts, review memory requirements because the downstream fit processes the training cohort as a single batch.

    python train.py --manifest PATH --out NEW_OUTPUT_DIRECTORY
    python experiments/baseline_comparison.py --manifest PATH --out NEW_OUTPUT_DIRECTORY
    python experiments/ablation_study.py --manifest PATH --out NEW_OUTPUT_DIRECTORY

These commands train on supplied inputs and save weights, loss history, held-out scores and metrics. Equivalence to the manuscript training runs and figures remains unverified. The training implementation covers the scratch comparator and component ablations. Other manuscript comparators and attribution figures require their corresponding study workflows. Keep patient-linked exports private unless approved for redistribution.
