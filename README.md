# PUSL3123 Assessment 1: CIFAR-10 Set Exercises

PyTorch notebooks for the CIFAR-10 set exercises. Each exercise is a separate notebook:

| Notebook | Exercise | What it does |
| --- | --- | --- |
| `Exercise 1 MLP.ipynb` | 1: Multi-Layer Perceptron | Trains a three-layer MLP, picks the optimiser on the validation set, and saves the shared experiment configuration. |
| `Exercise 2 CNN.ipynb` | 2: Convolutional Neural Network | Trains a CNN with three trainable layers (two convolutional, one linear) under the same conditions and compares it with the MLP (accuracy, training/validation loss, parameter count). |
| `Exercise 3 Regularisation.ipynb` | 3: Regularisation and generalisation | Evaluates dropout and data augmentation, each independently against the Exercise 2 CNN baseline, plus both combined. |
| `Exercise 4 Width and Depth.ipynb` | 4: Model width and depth | Trains three CNN widths and three CNN depths and compares accuracy, training loss, overfitting, parameters, and compute (MACs). |

All notebooks use the standard CIFAR-10 partitions: the 50,000 training images are split into a seeded 45,000 / 5,000 train/validation split, and the 10,000 test images are used only for final evaluation. They are never used for training, optimiser selection, or checkpoint selection.

## Environment setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The versions in `requirements.txt` (PyTorch 2.15.0) are the ones used to produce the saved outputs. On Windows, `pip install -r requirements.txt` installs the CPU build of PyTorch. To use an NVIDIA GPU, install the CUDA build of the same version first (this is how Exercises 3 and 4 were run):
`pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132`.
On a CPU-only machine you can install the smaller CPU build instead:
`pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu`.

## Running the notebooks

**Run them in order.** Later notebooks read files saved by earlier ones:

1. `Exercise 1 MLP.ipynb` saves `outputs/exercise1 config.json` (seed, batch size, epochs, normalisation statistics, chosen optimiser, validation indices) and the MLP metrics and history.
2. `Exercise 2 CNN.ipynb` trains the CNN with the same split and settings, reads the MLP metrics for the comparison table, and saves `outputs/exercise2 config.json` (the CNN's architecture, normalisation and optimiser).
3. `Exercise 3 Regularisation.ipynb` reads both configuration files: the Exercise 2 settings and optimiser, and the Exercise 1 validation indices (to check the split is the same). Its baseline is the Exercise 2 CNN, trained the same way.
4. `Exercise 4 Width and Depth.ipynb` reads the same two files. Exercises 3 and 4 do not depend on each other and can be run in either order.

If a required file is missing, the notebook stops with a message naming the notebook to run first.

- **Locally:** open each notebook with `jupyter notebook`, then use *Kernel > Restart Kernel and Run All*. You can also run them headless:

  ```bash
  jupyter nbconvert --to notebook --execute --inplace "Exercise 1 MLP.ipynb"
  jupyter nbconvert --to notebook --execute --inplace "Exercise 2 CNN.ipynb"
  jupyter nbconvert --to notebook --execute --inplace "Exercise 3 Regularisation.ipynb"
  jupyter nbconvert --to notebook --execute --inplace "Exercise 4 Width and Depth.ipynb"
  ```

- **Google Colab:** upload the notebooks, choose *Runtime > Change runtime type > GPU*, and run them in the order above in the same session, so the `outputs/` files are shared between them.

CIFAR-10 (about 170 MB) is downloaded into `data/` on the first run. That folder is ignored by git.

## Experimental setup

Settings shared by all four exercises: seed 42, batch size 128, cross-entropy loss, 30 training epochs, the same `random_split` 45,000 / 5,000 split (same 5,000 validation indices) and the same per-channel normalisation statistics. In every run the checkpoint with the lowest validation loss is kept and evaluated.

- **Exercise 1 (MLP):** `Flatten -> Linear(3072, 512) -> ReLU -> Linear(512, 256) -> ReLU -> Linear(256, 10)`, 1,707,274 parameters. Three optimisers (Adam lr=1e-3, Adam lr=1e-4, SGD lr=0.01 momentum=0.9) are each trained for 10 epochs, and the one with the lowest validation loss (Adam lr=1e-4) is used for the main run.
- **Exercise 2 (CNN):** `Conv(3,32,3)-ReLU-MaxPool -> Conv(32,64,3)-ReLU-MaxPool -> Flatten -> Linear(4096,10)`, 60,362 parameters (two convolutional layers and one linear output layer). Trained with Adam lr=1e-4, matching the Exercise 1 main run.
- **Exercise 3 (regularisation):** the Exercise 2 CNN and optimiser, trained four times from the same initialisation and mini-batch order:
  - baseline (the Exercise 2 CNN);
  - `Dropout(p=0.5)` between `Flatten` and the final `Linear` layer, which holds 68% of the parameters;
  - data augmentation: an independent random translation of up to ±4 px, a horizontal flip (p=0.5) and a rotation of up to ±10° for every training image, applied on the GPU;
  - dropout and augmentation combined.

  Training accuracy is always measured on the clean, unaugmented training images with dropout switched off.
- **Exercise 4 (width and depth):** six variations of the Exercise 2 CNN, trained with its optimiser from the same initialisation seed and mini-batch order. Every variation has two spatial stages (3×3 convolutions with ReLU, then `MaxPool2d(2)`), followed by `Flatten` and one `Linear(C×8×8, 10)` layer. The baseline (W2 = D2) is trained once and reused for both experiments.
  - **Widths** (2 conv layers + 1 linear layer, kernels per layer increasing): W1 16→32, W2 32→64, W3 64→128.
  - **Depths** (channel scale 32 / 64, both pooling steps kept): D1 1 conv layer (32), D2 2 conv layers (32→64), D3 4 conv layers (32, 32 → 64, 64; two convolutions per stage).
  - **Complexity** is reported as trainable parameters, multiply–accumulate operations (MACs) per image (counted analytically from the layer shapes), and median epoch time.

## Results (saved outputs)

| Model | Train acc. (%) | Val acc. (%) | Test acc. (%) | Train − test gap (pp) | Parameters |
| --- | --- | --- | --- | --- | --- |
| MLP (Exercise 1) | 73.70 | 54.58 | 54.06 | +19.64 | 1,707,274 |
| CNN (Exercise 2, CPU run) | 73.50 | 67.56 | 67.63 | +5.87 | 60,362 |
| Exercise 3 baseline (Exercise 2 CNN, GPU run) | 73.50 | 67.82 | 67.78 | +5.72 | 60,362 |
| CNN + dropout (p=0.5) | 72.29 | 68.14 | 68.50 | +3.79 | 60,362 |
| CNN + data augmentation | 67.09 | 65.72 | 66.05 | +1.04 | 60,362 |
| CNN + dropout + augmentation | 66.27 | 65.08 | 66.00 | +0.27 | 60,362 |

Exercise 4 (W2 and D2 are the same baseline model as Exercise 2):

| Variation | Conv layers | Kernels per stage | Parameters | MACs / image | Train loss | Val acc. (%) | Test acc. (%) | Train − test gap (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 narrow | 2 | 16 / 32 | 25,578 | 1.64 M | 0.973 | 63.66 | 63.53 | +3.02 |
| W2 baseline | 2 | 32 / 64 | 60,362 | 5.64 M | 0.783 | 67.82 | 67.78 | +5.72 |
| W3 wide | 2 | 64 / 128 | 157,578 | 20.73 M | 0.550 | 70.90 | 72.04 | +9.89 |
| D1 shallow | 1 | 32 / – | 21,386 | 0.91 M | 1.020 | 61.76 | 62.34 | +3.41 |
| D2 baseline | 2 | 32 / 64 | 60,362 | 5.64 M | 0.783 | 67.82 | 67.78 | +5.72 |
| D3 deep | 4 | 32-32 / 64-64 | 106,538 | 24.52 M | 0.665 | 70.00 | 70.38 | +7.03 |

All results come from a single seed (42). Exercises 1 and 2 were run on a CPU; Exercises 3 and 4 on an NVIDIA RTX 4050 laptop GPU with PyTorch 2.15.0 (CUDA 13.2 build). The Exercise 3 and 4 baseline uses the same split, initial weights and mini-batch order as Exercise 2, so it matches the Exercise 2 run up to floating-point rounding differences between CPU and GPU (validation 67.82% vs 67.56%, test 67.78% vs 67.63%, best epoch 29 in both). With `torch.backends.cudnn.deterministic = True`, re-running on the same hardware and PyTorch version reproduces these numbers; a different PyTorch version or GPU can change them slightly (by a few tenths of a percentage point).

## Expected runtime

After the dataset has downloaded:

| Notebook | Epochs trained | Measured time |
| --- | --- | --- |
| Exercise 1 | 60 (3 × 10 optimiser selection + 30 main run) | about 8 minutes on a laptop CPU |
| Exercise 2 | 30 | about 27 minutes on a laptop CPU (about 53 seconds per epoch) |
| Exercise 3 | 120 (4 runs × 30) | about 8 to 15 minutes on an RTX 4050 laptop GPU |
| Exercise 4 | 150 (5 distinct runs × 30; the baseline is reused) | about 11 to 16 minutes on an RTX 4050 laptop GPU |

All four notebooks run on a CPU or a GPU without changes. On a GPU the baseline CNN trains in about 2 to 4 seconds per epoch (timing depends on other load on the machine); on a CPU, expect Exercises 3 and 4 to take several hours each (the wide and deep models in Exercise 4 are the slowest).

## Outputs

All outputs go to `outputs/`. Figures are saved at 300 dpi in `outputs/figures/`.

### Exercise 1 outputs

| File | Contents |
| --- | --- |
| `exercise1 config.json` | Seed, batch size, epochs, normalisation statistics, chosen optimiser, validation indices (the validation indices are checked by Exercises 3 and 4) |
| `exercise1 history.csv` | Per-epoch train/validation loss and accuracy, and the epoch time |
| `exercise1 metrics.json` | Final train/validation/test loss and accuracy, accuracy gap, best epoch, parameter count, per-class accuracy, top confused pairs |
| `exercise1 best model.pt` | `state_dict` of the epoch with the lowest validation loss |
| `figures/exercise1 *.png` | Loss curves, accuracy curves, optimiser comparison, confusion matrix, sample images, class distribution |

### Exercise 2 outputs

| File | Contents |
| --- | --- |
| `exercise2 config.json` | Seed, batch size, epochs, split sizes, CNN architecture, normalisation statistics and optimiser (read by Exercises 3 and 4) |
| `exercise2 history.csv` | Per-epoch train/validation loss and accuracy, and the epoch time |
| `exercise2 metrics.json` | Final train/validation/test loss and accuracy, accuracy gap, best epoch, parameter count, optimiser, training time, device |
| `exercise2 best model.pt` | `state_dict` of the epoch with the lowest validation loss |
| `exercise2 MLP vs CNN comparison.csv` | MLP and CNN side by side: training/validation/test accuracy, training/validation loss, parameter count |
| `figures/exercise2 loss curves.png` | CNN training and validation loss |
| `figures/exercise2 accuracy curves.png` | CNN training and validation accuracy |
| `figures/exercise2 confusion matrix.png` | CNN test-set confusion matrix |

### Exercise 3 outputs

| File | Contents |
| --- | --- |
| `exercise3 comparison.csv` | One row per configuration: dropout rate, augmentation, best epoch, train/validation/test loss and accuracy, train − test gap, parameter count |
| `exercise3 metrics.json` | The same results in full, plus the train − validation gap, training time and device per run |
| `exercise3 history.csv` | Per-epoch train/validation loss and accuracy for all four runs |
| `exercise3 per_class_accuracy.csv` | Per-class test accuracy for each run, and the change caused by augmentation and by dropout |
| `exercise3 baseline model.pt`, `exercise3 dropout model.pt`, `exercise3 augmentation model.pt`, `exercise3 combined model.pt` | `state_dict` of each run's lowest-validation-loss epoch |
| `figures/exercise3 augmentation samples.png` | Original training images next to augmented versions |
| `figures/exercise3 training curves.png` | Training/validation loss and accuracy of all four runs |
| `figures/exercise3 comparison.png` | Train/validation/test accuracy bars and the train − test gap per configuration |

### Exercise 4 outputs

| File | Contents |
| --- | --- |
| `exercise4 comparison.csv` | One row per variation: conv layers, kernels per stage, parameters, MACs per image, best epoch, train/validation/test loss and accuracy, train − test gap, median epoch time |
| `exercise4 metrics.json` | The same results in full, plus the receptive field, final-epoch training loss, train − validation gap, and mean/median/total training time per variation |
| `exercise4 history.csv` | Per-epoch train/validation loss and accuracy for all six variations |
| `exercise4 per_class_accuracy.csv` | Per-class test accuracy for each variation, and the W3 − W1 and D3 − D1 gains |
| `exercise4 width1_narrow model.pt`, `exercise4 width2_baseline model.pt`, `exercise4 width3_wide model.pt`, `exercise4 depth1_shallow model.pt`, `exercise4 depth2_baseline model.pt`, `exercise4 depth3_deep model.pt` | `state_dict` of each variation's lowest-validation-loss epoch |
| `figures/exercise4 training curves.png` | Training loss and validation accuracy per epoch for the width and depth experiments |
| `figures/exercise4 width depth comparison.png` | Validation accuracy, test accuracy and training loss against the three widths and the three depths |
| `figures/exercise4 complexity tradeoff.png` | Validation accuracy and train − test gap against parameter count, and MACs per image with median epoch time |
