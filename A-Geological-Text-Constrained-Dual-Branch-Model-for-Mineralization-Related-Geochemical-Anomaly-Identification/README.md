# A Geological Text Constrained Dual-Branch Model for Mineralization-Related Geochemical Anomaly Identification

## Project overview

This project uses geological descriptions as prior knowledge to improve the identification of mineralization-related geochemical anomalies. It combines structured geochemical measurements with geological text describing stratigraphy, lithology, and geological setting. The released code covers four stages: domain-adaptive pretraining of GeoBERT, dual-branch model definition, supervised model training, and full-region inference.

The case study in the accompanying manuscript is a gold-polymetallic mineralization district in southeastern Hubei Province, China. The method is designed to assess geochemical patterns in their geological context, rather than treating an element anomaly or spatially adjacent cells as evidence on its own.

## Method at a glance

GeoBERT starts from `bert-base-chinese` and is further pretrained with masked language modeling (MLM) on geological text. The manuscript describes using text from *Geology of Mineral Resources in China: Hubei Volume* and excluding descriptions specific to southeastern Hubei from the pretraining corpus to reduce regional information leakage. The resulting contextual text representations are projected to the same 128-dimensional feature space as the geochemical representations.

The model encodes 39 geochemical variables as element tokens with an FT-Transformer-style encoder. It then learns complementary representations in two branches:

- **Spectrum branch:** models associations among elements. Cross-attention uses the geochemical element representations as queries and geological text representations as keys and values, so the text can influence which elemental relationships are learned.
- **Spatial branch:** models the center cell and its eight neighbors in a 3 × 3 grid. Attention aggregates neighborhood features, with a learnable bias from the semantic similarity of the center and neighboring geological descriptions. This reduces the influence of neighbors from dissimilar geological settings.

Learnable gates fuse the branch representations before a classifier predicts the mineralization-related anomaly score. The training code also provides single-branch and text-constraint ablations.

## Study data and reported result

The manuscript describes stream-sediment geochemical data with 39 major- and trace-element indicators, matched to geological descriptions on a 1 km × 1 km grid. Positive and negative samples are selected using buffers around known deposits; spatially sparse sampling is then used to reduce dependence between adjacent samples. The reported experiment uses 1,024 samples split into training and test sets at a 7:3 ratio. The manuscript reports 88.31% accuracy and a ROC-AUC of 0.9283 for the complete text-constrained dual-branch model (A0). These are manuscript-reported results; this code repository does not include the input data or trained checkpoints needed to reproduce them directly.

## Repository contents

```text
pretraining/run_mlm.py   GeoBERT MLM domain-adaptive pretraining
train/model.py           Model architecture and network components
train/train.py           Supervised training and experiment presets
train/inference.py       Full-region probability inference
requirements.txt         Python dependencies
```

Input workbooks, geological text corpora, pretrained language models, trained checkpoints, and generated prediction files are not included. Obtain and use these materials only where their data and model terms permit.

## Environment

The code was organized against Windows, Python 3.10.14, PyTorch 2.0.0, and Transformers 4.24.0. The inspected computer has an NVIDIA RTX 3060 Laptop GPU with 6 GB of memory. 

## Prepare local inputs

Place the files in the following locations, or edit the corresponding script constants:

```text
data/
  geology_train.txt
  geology_valid.txt
  train_spatial_leakage_removed.xlsx
  region_geochemical_text.xlsx
pretrained_models/
  bert-base-chinese/
  hubei-v1/                 optional
  hubei-v2/
checkpoints/
  best.pt
```

The training-label workbook must contain `OID`, `row`, `col`, and `label`. The region workbook must contain `OID`, `row`, `col`, a `DESCRIPTOR` geological-text column, and the 39 geochemical feature columns. In the current training implementation, the 39 feature columns are read from zero-based column positions 5 through 43; preserve their order between training and inference. Supply the same preprocessing and spatial matching used to create the study inputs. The scripts in this repository expect prepared Excel workbooks and do not recreate the study's source-data processing pipeline.

The MLM script expects one geological text document per line in each `.txt` file. It saves the model under `models/mlm/hubei-v2` and writes logs under `logs/`. The supervised training script's default GeoBERT directories are under `pretrained_models/`; after pretraining, either place the saved model there or update `BERT_PATHS` in `train/train.py`.

## Run the pipeline

### 1. Domain-adaptive pretraining (optional)

```powershell
python pretraining/run_mlm.py
```

The script uses `bert-base-chinese`, a maximum sequence length of 512, MLM probability 0.15, batch size 8, and 30 epochs by default. It reads `data/geology_train.txt` and `data/geology_valid.txt`. Set the corpus and output paths in the script before running. The corpus used for pretraining should follow the manuscript's leakage-control procedure.

### 2. Train the dual-branch model

In `train/train.py`, set `EXPERIMENT = "full"` for the complete model and choose `BERT_VARIANT` (for example, `"hubei-v2"`). The checked-in default is an ablation (`"spatial_geo"`), so change it when running the complete configuration. Then run:

```powershell
python train/train.py
```

The available experiment presets are `full`, `spectral`, `spatial`, `geo`, `text`, `spectral_geo`, `spatial_geo`, `spectral_spatial_geo`, `spectral_text_spatial_geo`, `spectral_geo_spatial_text`, and `geo_text`. The manuscript's experiments map to the presets as follows:

| Manuscript experiment | Preset | Configuration |
|---|---|---|
| A0 | `full` | Both branches; text constrains both |
| A1 | `spectral_text_spatial_geo` | Both branches; text constrains spectrum only |
| A2 | `spectral_geo_spatial_text` | Both branches; text constrains spatial only |
| A3 | `spectral_spatial_geo` | Both branches; no text constraints |
| A4 / A5 | `spectral` / `spatial` | Single branch with its text constraint |
| A6 / A7 | `spectral_geo` / `spatial_geo` | Single branch without text constraints |
| A8 | `text` | Text-only baseline |

Training outputs, including the best checkpoint, are written below `outputs/training/`.

The manuscript protocol uses 100 epochs and fine-tunes the last four GeoBERT encoder layers while keeping the preceding layers frozen. These are the current defaults in the training script; review the configuration block before changing an experiment.

### 3. Run full-region inference

Set `MODULE_NAME` in `train/inference.py` to the architecture used for the checkpoint, and set `CHECKPOINT_PATH` to that run's `model/best.pt`. Also confirm `REGION_FILE` points to the prepared region workbook. The module configuration must match the checkpoint. Run:

```powershell
python train/inference.py
```

The script writes probability predictions (`predictions.csv` and `predictions.xlsx`) and a `summary.json` under the inference output directory. Predictions are scores; they are not thresholded into labels.

### 4. Run the tests

```powershell
python -m unittest discover -s tests -v
```

The tests use a small temporary BERT model and synthetic inputs. They check module/checkpoint compatibility, neighborhood and element ordering, prediction saving, and agreement between cached and uncached inference; they do not require the study dataset or trained GeoBERT weights.
