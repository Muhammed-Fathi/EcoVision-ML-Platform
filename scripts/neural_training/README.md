# A6 CP01 — neural training commands

Run from the repository root. The test split is sealed: no script reads it for
training, tuning, selection or indexing.

## Setup

Windows (Command Prompt, Python 3.11):

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements-neural.txt -c constraints.txt
python scripts\download_plant_disease.py --source github --work-dir .cache\plantvillage\upstream --manifest-path .cache\plantvillage\manifest.local.json
python scripts\neural_training\verify_data.py --hash-images
```

Linux: the same with `python3.11 -m venv .venv && source .venv/bin/activate`
and forward slashes. For an NVIDIA GPU, install the CUDA wheels first (see the
comments in `requirements-neural.txt`).

The download writes a fresh local manifest under `.cache/`, so the committed
`data/plant_disease/manifest.json` is never rewritten. If you already have
PlantVillage, pass `--data-root` (the folder containing `raw/color`) or set
`ECOVISION_LOCAL_PLANT_DATASET_DIR`; `verify_data.py --hash-images` proves it is
byte-identical for the train and validation images.

## Pretrained weights (MobileNetV3-Small, EfficientNet-B0)

```bash
python scripts/neural_training/fetch_pretrained_weights.py
```

Downloads torchvision's official `IMAGENET1K_V1` files into
`.cache/neural_weights/` and checks the SHA-256 prefix in each filename. Offline:
download the two printed URLs yourself into that folder and rerun with
`--verify-only`. Nothing is ever substituted.

## Architecture cost benchmark (no training needed)

```bash
python scripts/neural_training/benchmark.py --output results/images_neural/training/efficiency_benchmark.json
```

## Full pipeline (authorised machine)

```bash
python scripts/neural_training/run_full_pipeline.py --device cuda            # GPU
python scripts/neural_training/run_full_pipeline.py --device cpu --threads 8  # CPU (slow)
```

Add `--resume` after an interruption. Or run the steps individually:

```bash
python scripts/neural_training/tune.py  --arch mobilenet_v3_small --evidence-dir results/images_neural/training/tuning
python scripts/neural_training/train.py --arch mobilenet_v3_small --config .cache/a6_staging/tuning/mobilenet_v3_small/best_config.json --evidence-dir results/images_neural/training/mobilenet_v3_small
python scripts/neural_training/train.py --arch custom_cnn
python scripts/neural_training/train.py --arch efficientnet_b0
python scripts/neural_training/select_model.py --runs .cache/a6_staging/runs/custom_cnn-full .cache/a6_staging/runs/mobilenet_v3_small-full .cache/a6_staging/runs/efficientnet_b0-full
python scripts/neural_training/export_case_index.py
```

On Windows use backslashes and `^` for line continuation. If a GPU runs out of
memory, lower `--batch-size`.

## Run kinds

| `--run-kind` | Data | Use |
|---|---|---|
| `full` (default) | all 38,513 train / 4,239 validation images | the only model candidates |
| `pilot` | 100 train images per class, all validation | feasibility, never a model |
| `smoke` | 4 train / 2 validation per class | pipeline check |

Pilot/smoke artifacts can only be exported to staging
(`select_model.py --allow-unqualified --artifact-dir ... --results-dir ...`), and
`NeuralRuntime.load` refuses them unless `allow_unqualified=True`.

## Outputs

| Path | Content | In Git? |
|---|---|---|
| `.cache/a6_staging/` (or `$ECOVISION_NEURAL_STAGING_DIR`) | runs, checkpoints, case index, validation outputs | no |
| `models/images_neural/` | selected model artifacts | no, until approved |
| `results/images_neural/training/` | metrics, curves, confusion matrices, comparison | yes |
