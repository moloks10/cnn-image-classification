# CNN Generalisation on CIFAR-10

Diagnosing and fixing overfitting in a convolutional neural network image classifier.

## Summary

A baseline CNN trained on CIFAR-10 reached 76.8% test accuracy but showed a widening gap between training and validation loss after epoch 5, a clear overfitting signal. Rather than treating "more layers" as the fix, I diagnosed *why* it was overfitting and applied targeted architectural and training changes. The result: test accuracy up to 80.2%, and test loss down from 1.07 to 0.58, a much larger relative improvement than the accuracy gain alone suggests, meaning the improved model's predictions are more confident and better calibrated, not just more often correct.

| Model | Test Accuracy | Test Loss |
|---|---|---|
| Baseline CNN | 76.8% | 1.07 |
| Improved CNN | **80.2%** | **0.58** |

## Diagnosis → Fix

Each change addresses a specific failure mode observed in the baseline, this wasn't a random grid of tweaks:

| Problem observed in baseline | Fix applied |
|---|---|
| Train/val loss diverge after ~epoch 5 (overfitting) | Data augmentation: random horizontal flip, translation, zoom |
| No normalisation between conv layers → unstable/slow convergence | Batch normalisation after every convolution |
| `Flatten()` + `Dense(512)` creates a huge parameter count relative to a 32×32 input, encouraging memorisation | Replaced with `GlobalAveragePooling2D` |
| Fixed learning rate risks plateauing | `ReduceLROnPlateau` |
| Training runs a fixed 40 epochs regardless of overfitting | `EarlyStopping` with `restore_best_weights` |
| Baseline caps at 2 conv blocks (32→64 filters) | Added a third block (128 filters) for more representational capacity |

## Architecture

**Baseline** (`01_baseline_cnn.ipynb`): 2× [Conv2D → Conv2D → MaxPool → Dropout] blocks (32, 64 filters) → Flatten → Dense(512) → Dense(10, softmax). Trained 40 epochs, batch size 32, Adam optimiser.

**Improved** (`02_improved_cnn.ipynb`): Augmentation layers (RandomFlip, RandomTranslation, RandomZoom) → 3× [Conv2D → BatchNorm → ReLU → Conv2D → BatchNorm → ReLU → MaxPool → Dropout] blocks (32, 64, 128 filters) → GlobalAveragePooling2D → Dense(128) → Dense(10, softmax). Trained up to 80 epochs with early stopping (patience 6) and LR reduction on plateau.

## Results

Both notebooks contain the full training run with loss/accuracy curves. The baseline shows classic overfitting: validation loss climbs while training loss keeps falling. The improved model's train and validation curves stay much closer together throughout training, direct visual evidence the fixes worked as intended, not just a lucky final-epoch number.

## Stack

TensorFlow / Keras, NumPy, Matplotlib. Trained on Google Colab (T4 GPU).

## Files

- `01_baseline_cnn.ipynb` — baseline model, training run, evaluation
- `02_improved_cnn.ipynb` — improved model, training run, evaluation
