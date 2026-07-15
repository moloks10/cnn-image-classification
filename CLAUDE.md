# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

This repo is a small ML case study, not an application. It contains two self-contained Jupyter notebooks that train and compare CNN image classifiers on CIFAR-10, diagnosing and fixing overfitting between the first and second model. There is no package/module code, no CLI, and no test suite — all logic lives inside notebook cells.

- `01_baseline_cnn.ipynb` — baseline CNN, deliberately simple, exhibits overfitting.
- `02_improved_cnn.ipynb` — same problem, with fixes applied to address the specific overfitting causes observed in the baseline.
- `README.md` — the write-up: results table, diagnosis-to-fix mapping, and architecture summary for both models. Treat this as the source of truth for *why* each change was made; keep it in sync if a notebook's approach changes.

## Environment and running the notebooks

- Written for and originally trained on Google Colab (T4 GPU) — cells reference `google.colab.drive` and Colab-style file paths (`/content/drive/MyDrive/...`) for the sample prediction image at the end of each notebook. These cells will not run as-is outside Colab; treat them as inert unless the user is working in Colab or wants them adapted to local paths.
- Stack: TensorFlow/Keras, NumPy, Matplotlib, scikit-image (`skimage.transform.resize`, used only for the ad-hoc prediction-on-a-custom-image cell at the end of each notebook).
- No requirements.txt, environment.yml, or dependency manifest exists — dependencies are whatever the Colab runtime provides.
- No build, lint, or test commands exist for this repo. Do not invent CI/lint/test tooling unless the user asks for it.
- Trained model weights (`*.h5`) and notebook checkpoints (`.ipynb_checkpoints/`) are gitignored — never expect them to be present in the repo.

## Architecture (both models share this data pipeline)

Load CIFAR-10 via `keras.datasets.cifar10` → normalize pixel values to `[0,1]` → one-hot encode labels with `keras.utils.to_categorical` → build a `Sequential` model → compile with `categorical_crossentropy` / `adam` → `model.fit` with `validation_split=0.2` → plot loss/accuracy curves → `model.evaluate` on the held-out test set → save to `.h5` → run a single ad-hoc prediction on an external image.

The two notebooks diverge only in the model architecture and training regimen, matching the diagnosis→fix table in `README.md`:

| Aspect | `01_baseline_cnn.ipynb` | `02_improved_cnn.ipynb` |
|---|---|---|
| Augmentation | none | `RandomFlip`, `RandomTranslation`, `RandomZoom` layers baked into the model |
| Conv blocks | 2 blocks (32, 64 filters), plain `Conv2D` + `relu` | 3 blocks (32, 64, 128 filters), `Conv2D(use_bias=False)` → `BatchNormalization` → `Activation('relu')` |
| Head | `Flatten()` → `Dense(512)` → `Dropout` → `Dense(10)` | `GlobalAveragePooling2D()` → `Dense(128)` → `Dropout(0.5)` → `Dense(10)` |
| Training | fixed 40 epochs | up to 80 epochs with `EarlyStopping(patience=6, restore_best_weights=True)` and `ReduceLROnPlateau` |

When modifying one notebook to test a new idea, check whether the change should be reflected in the other notebook and in the `README.md` comparison table/diagnosis mapping — the value of this repo is the *contrast* between baseline and improved, not either notebook in isolation.
