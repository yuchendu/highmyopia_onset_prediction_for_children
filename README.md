# Multi-Year High Myopia Prediction (C2)

A PyTorch research framework for estimating eye-level high myopia status at 1, 2, and 3 years after a baseline examination in children. The model uses color fundus photographs, baseline clinical features, or both. Individualized non-negative logit increments (C2) enforce non-decreasing predicted probabilities: p1 ≤ p2 ≤ p3.

The outputs estimate high myopia status at each follow-up, not first-onset probability in a particular year. This is a research prototype, not a clinical diagnostic or treatment tool. Monotonicity is a modeling assumption; it does not establish clinical validity or probability calibration.

## 1. Installation

Python 3.11 is recommended. Create and activate an environment, install a compatible PyTorch/torchvision build for your CPU or GPU using the [official installation guide](https://pytorch.org/get-started/locally/), and install the project dependencies:

```bash
conda create -n myopia_env python=3.11 -y
conda activate myopia_env
# Install the appropriate PyTorch/torchvision build here (see guide above).
pip install -r requirements.txt
```

Run the commands below from the repository root. Use `--device auto` (default), `--device cpu`, or `--device cuda:0` as appropriate. Obtain an authorized **trained C2 checkpoint** (`best.pt`) from the study team; generic ImageNet, RETFound or DINO pretraining weights alone are not trained risk models.

## 2. Choose an operation

| Command | Purpose | Follow-up labels required? |
| --- | --- | --- |
| `predict` | Single-eye or batch risk prediction | No |
| `evaluate` | External-cohort evaluation with a frozen model | Yes (at least one per eye) |
| `test` | Reproduce the locked internal test set | Yes (exact original test CSV) |
| `train` | Train a new C2 model | Yes |

`predict` and `evaluate` restore the complete trained model, preprocessing, clinical normalization and decision thresholds from the checkpoint. They do not optimize parameters, recalibrate probabilities, select thresholds, or download pretraining weights. C2 v1-format checkpoints are supported without retraining.

## 3. Predict individual risk (no follow-up labels)

Place an authorized fundus-only checkpoint at `weights/best.pt` and a baseline photograph at `images/DEMO001_R.png` (example paths only).

### Single eye

```bash
python main.py predict --checkpoint weights/best.pt --image images/DEMO001_R.png --eye-id DEMO001_R
```

The terminal displays three estimated probabilities (`prob_y1` to `prob_y3`) and three threshold-based predictions (`pred_y1` to `pred_y3`). Results are also written to `results/predict/<run_id>/predictions.csv`.

For a combined checkpoint using all four baseline clinical features:

```bash
python main.py predict --checkpoint weights/combined_best.pt --image images/DEMO001_R.png --eye-id DEMO001_R --se-0 -4.5 --al 24.8 --gender 0 --age 10
```

For a clinical-only checkpoint trained on SE alone:

```bash
python main.py predict --checkpoint weights/se_best.pt --eye-id DEMO001_R --se-0 -4.5
```

Supply exactly the baseline features required by the checkpoint. Confirm the sex/gender coding with the study team; the values shown here are fictional examples, not a coding specification.

### Batch prediction

Prepare `predict.csv`, with one baseline row per eye. A fundus-only example:

```csv
eye_id,img
DEMO001_R,DEMO001_R.png
DEMO001_L,DEMO001_L.png
```

```bash
python main.py predict --checkpoint weights/best.pt --csv predict.csv --image-root images
```

Use `examples/predict_fundus.csv` or `examples/predict_combined.csv` as a schema template. Do not include follow-up label or mask columns in prediction inputs. Clinical-only checkpoints require no images. The example filenames are fictional; no patient images are distributed.

## 4. Evaluate on an external cohort

Prepare a CSV containing baseline inputs and observed annual high myopia labels. Example for a fundus-only model:

```csv
eye_id,img,label_y1,label_y2,label_y3
DEMO001_R,DEMO001_R.png,0,1,1
DEMO001_L,DEMO001_L.png,0,0,
DEMO002_R,DEMO002_R.png,1,1,1
DEMO003_L,DEMO003_L.png,0,0,0
```

```bash
python main.py evaluate --checkpoint weights/best.pt --csv external.csv --image-root images --bootstrap 1000
```

For combined models, include the required clinical columns in the same CSV (see `examples/external_combined.csv`). For clinical-only models, omit `img` and `--image-root`.

### Input fields

| Column | Definition |
| --- | --- |
| `eye_id` | Required pseudonymous eye identifier, ending in `_L` or `_R`. Both eyes of the same child must share the identifier prefix. |
| `child_id` | Optional for prediction/external evaluation; derived from `eye_id` if absent. If supplied, it must match the prefix. |
| `img` | Required for image-based checkpoints; relative image path within `--image-root`. |
| `se_0` | Baseline spherical equivalent in diopters (if required by the checkpoint). |
| `al` | Baseline axial length in mm (if required). |
| `gender` | Numeric coding consistent with the model's development protocol (if required). |
| `age` | Baseline age in years (if required). |
| `label_y1`–`label_y3` | For evaluation: observed high myopia status at each annual follow-up (`0` = negative, `1` = positive, blank = missing). A completely unobserved year may be omitted. At least one observed label per eye is required. |
| `mask_y1`–`mask_y3` | Optional for external evaluation; inferred from observed labels. If provided, must agree with label availability. |

Use baseline inputs only, a consistent high myopia definition (e.g., SE ≤ −6.00 D when specified by the study protocol), and consistent follow-up windows. Do not encode missing outcomes as negatives. The external evaluator retains observed positive-to-negative sequences and reports their count rather than silently excluding cases that contradict the model assumption.

External inputs do not require a cohort field or unused clinical features. File extensions are used as supplied by default (`--extension as-is`); `--extension auto` can resolve common image suffixes. Preprocessing (image size and normalization) is taken from the checkpoint. The evaluator does not verify clinical eligibility, image quality, acquisition compatibility, or participant independence; these must be established by the study team. Exact matches to a recorded development CSV hash are flagged, but a different hash does not establish independence.

### Results

Each run writes a new directory under `results/evaluate/` (or use `--output-dir` to select the parent directory).

| File | Contents |
| --- | --- |
| `annual_metrics.csv` | Year-specific sample counts, prevalence, AP, AUPRC, recall, precision, specificity, F1, AUROC and Brier score. |
| `predictions.csv` | Pseudonymous eye/child identifiers, observed labels and masks, three probabilities and three threshold-based predictions. |
| `metrics.json` | Full metrics, three-year mean AP, temporal violation rate, frozen thresholds, checkpoint/input hashes, observed reversal count, and child-cluster bootstrap confidence intervals for selected metrics. |

For prediction-only runs, `prediction_info.json` records model and threshold provenance; performance metrics are not computed without ground truth. External exports omit image paths and baseline clinical values by design. They still contain participant-level results and must be kept private.

**Interpretation:** AP is the primary ranking metric; trapezoidal AUPRC is reported separately. Both depend on positive prevalence. Recall should be interpreted alongside precision and specificity. When a year contains only one outcome class, AP/AUPRC/AUROC are reported as unavailable under this implementation. Three-year mean AP requires all three annual AP values. Confidence intervals are resampled by child to account for paired eyes. Decision thresholds are frozen from the development validation set, not tuned on the external cohort. Because thresholds may differ by year, binary decisions can be non-monotonic even though probabilities are monotonic. Scores from weighted/focal losses or different clinical populations may be poorly calibrated; do not interpret them as validated absolute clinical risks without further evaluation.

## 5. Reproduce the locked internal test

Obtain the original authorized `test.csv` used to train the checkpoint and place it in `data/prepared/labels_joint/`:

```bash
python main.py test --checkpoint weights/best.pt --label-dir data/prepared/labels_joint --image-root images --extension as-is --bootstrap 1000
```

The test CSV must match the recorded SHA-256 hash exactly. The internal test command retains the original strict input schema and hash validation. Use `evaluate`, not `test`, for new cohorts. Results are written relative to the checkpoint in `test_<checkpoint_stem>/`; for `weights/best.pt`, this is `test_best/` in the repository root. This original command can overwrite its previous test results; archive them if needed.

## 6. Train a model (optional)

Prepare `train.csv`, `valid.csv` and `test.csv` under `data/prepared/labels_joint/`, using `examples/train_schema.csv` as the full schema reference. The training schema additionally requires `child_id`, `cohort`, `img`, the configured clinical columns and all three label/mask pairs. Retain the same child-level split for all model comparisons, with both outcome classes represented each year in training and validation. The original training pipeline rejects observed positive-to-negative label sequences; review such records under a prespecified protocol before inclusion. The example files are schemas, not sufficient training data.

```bash
python main.py train --model resnet50 --image-root images --extension as-is --amp
python main.py train --model densenet121 --image-root images --extension as-is --amp
python main.py train --model convnext_tiny --image-root images --extension as-is --amp
python main.py train --model dinov2 --image-root images --extension as-is --freeze --lr 0.001 --amp
python main.py train --model dinov3 --image-root images --extension as-is --freeze --lr 0.001 --amp
python main.py train --model retfound_mae --weights weights/RETFound_cfp.pth --image-root images --extension as-is --freeze --lr 0.001 --batch-size 8 --amp
```

Clinical-only and combined models:

```bash
python main.py train --mode metadata --columns se_0 al gender age --lr 0.001 --batch-size 64
python main.py train --mode combine --model resnet50 --columns se_0 al gender age --image-root images --extension as-is --amp
```

All models use the C2 head and masked binary cross-entropy by default. Checkpoint selection uses mean validation AP across three years. Outputs are saved under `runs/<mode>/<model>/<run_id>/`, including `checkpoints/best.pt`, `checkpoints/last.pt`, `history.csv` and validation metrics. DINO adapters use timm. RETFound requires a compatible local color fundus pretraining checkpoint (see the [official repository](https://github.com/rmaphoh/RETFound)); this adapter uses CLS-token pooling. Actual foundation-model pretrained weights have not yet been verified end to end in this release.

For further options:

```bash
python main.py --help
python main.py predict --help
python main.py evaluate --help
python main.py test --help
python main.py train --help
```

## 7. Research use and data protection

Use only authorized data and trusted checkpoints. All examples are fictional. Do not upload original images, patient-level CSVs, prediction exports, internal configurations or unauthorized weights. Checkpoints may embed local paths, dataset hashes and other study metadata. Share them through approved institutional channels and review them before distribution. `.gitignore` is a convenience, not a guarantee of anonymization; previously tracked files and Git history must be reviewed separately.

The clinical interfaces have been regression-tested using synthetic inputs and compatible existing clinical checkpoints. These tests establish software compatibility, not real-world performance. Independent external validation, calibration, appropriate data governance, and clinical review are required before any patient-care application.
