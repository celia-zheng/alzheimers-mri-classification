# Alzheimer's Detection from Brain MRI

Deep learning models that classify **Alzheimer's disease and dementia severity from
structural brain MRI**, trained on the [OASIS-1][oasis] cross-sectional dataset.

The project benchmarks **nine architectures across two modelling strategies** — treating
the brain as a stack of 2D slices, versus treating it as a single 3D volume — on the same
data, with the same splits and the same metrics, so the approaches can be compared
directly.

[oasis]: https://sites.wustl.edu/oasisbrains/home/oasis-1/

---

## The problem

OASIS-1 contains T1-weighted MRI scans of 416 subjects aged 18–96, labelled by clinical
dementia rating. Two classification tasks are posed:

| Task | Classes |
|------|---------|
| **Binary** | `Nondemented` vs `Demented` (very mild, mild, and moderate collapsed into one positive class) |
| **Multiclass** | `Nondemented` · `Very mild` · `Mild/Moderate` |

The classes are heavily imbalanced — most subjects are nondemented, and *moderate*
dementia is rare — so **balanced accuracy and ROC-AUC are the metrics that matter here.**
Plain accuracy is reported for completeness but is easy to inflate by predicting the
majority class, and should not be read as the headline number.

---

## Two modelling strategies

**2D — slice-wise.** Each MRI volume is reduced to 2D axial slices and fed to standard
ImageNet-pretrained image classifiers. Cheap to train and lets you reuse pretrained
weights, but each slice is seen independently, so the model never sees the 3D structure
of the brain.

**3D — volume-wise.** The full `121 × 145 × 121` volume goes in as a single input to a 3D
CNN. The model sees true spatial context, at a much higher compute cost and with no
pretrained weights to start from.

---

## Results

Held-out test set. **BAC** = balanced accuracy, **AUC** = ROC-AUC. Best in each column
in **bold**.

### 3D — volume-wise (binary)

| Model | Test BAC | Test AUC |
|-------|---------:|---------:|
| 3D ResNet-50 | **0.869** | **0.869** |
| 3D ResNet-101 | 0.860 | 0.860 |
| Custom 3D CNN (7 blocks) | 0.842 | 0.842 |
| 3D DenseNet-169 | 0.826 | 0.826 |
| 3D ResNet-34 | 0.809 | 0.809 |
| 3D DenseNet-121 | 0.793 | 0.793 |
| 3D ResNet-152 | 0.785 | 0.785 |
| Custom 3D CNN (10 blocks) | 0.776 | 0.776 |
| 3D ResNet-18 | 0.734 | 0.734 |
| Baseline 3D CNN | 0.700 | 0.700 |

3D DenseNet-201 and -264 were trained and tuned, but their notebooks don't record a final
test score, so they're omitted rather than guessed at.

### 2D — slice-wise

| Model | Binary BAC | Binary AUC | Multiclass BAC | Multiclass AUC |
|-------|-----------:|-----------:|---------------:|---------------:|
| DenseNet-121 | **0.771** | **0.884** | 0.549 | 0.808 |
| InceptionV3 | 0.723 | 0.851 | **0.605** | 0.805 |
| VGG16 | 0.722 | 0.777 | 0.613 | 0.809 |
| ShuffleNetV2 | 0.713 | 0.846 | 0.574 | 0.827 |
| BrainNet2D (custom) | 0.647 | 0.857 | 0.447 | **0.834** |

### What the numbers say

- **3D beats 2D.** The best volume-wise model (3D ResNet-50, 0.869 BAC) clears the best
  slice-wise model (DenseNet-121, 0.771 BAC) by ~10 points. Spatial context appears to
  carry real signal that slice-wise models throw away.
- **Bigger is not better.** ResNet-50 outperforms ResNet-101 and ResNet-152; the 7-block
  custom CNN beats the 10-block one. With only a few hundred subjects, the deeper
  networks overfit — visible directly in the 3D ResNet-152 train/test gap (0.883 train
  vs 0.785 test).
- **Multiclass is much harder than binary**, and the gap between accuracy and *balanced*
  accuracy is where it shows: BrainNet2D reaches 0.739 raw accuracy on multiclass but
  only **0.447** balanced accuracy — barely above chance for three classes. It is mostly
  predicting the majority class. This is exactly the trap the imbalance sets.


---

## Repository layout

Each folder holds the notebooks for one architecture family. `Final*` notebooks train the
reported model; `FinalHyperparameterTuning*` notebooks sweep the learning rate.

```
2d-brainnet/        custom 2D CNN, binary + multiclass
2d-densenet121/     DenseNet-121 (ImageNet-pretrained)
2d-inception-v3/    InceptionV3 (ImageNet-pretrained)
2d-shufflenet-v2/   ShuffleNetV2 (ImageNet-pretrained)
2d-vgg16/           VGG16 (ImageNet-pretrained)
2d-cnn-lstm/        2D CNN + LSTM hybrid
3d-brainnet/        baseline 3D CNN + custom 3D CNNs (7 and 10 blocks)
3d-densenet/        3D DenseNet-121 / 169 / 201 / 264
3d-resnet/          3D ResNet-18 / 34 / 50 / 101 / 152
```

Folder names were originally `3D DenseNet`, `Custom2DCNN_LSTM`, etc.; they've been
normalised to lowercase and hyphenated so they're painless on the command line.

---

## Running the notebooks

These were written for **Google Colab with a GPU** — they call `google.colab.drive` to
mount the OASIS data, and the 3D models in particular want a GPU. The path of least
resistance is to open a notebook in Colab and point the data path at your own copy of
OASIS-1.

To run locally instead:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Then replace the `drive.mount(...)` cell with a local path to the dataset.

**The data is not in this repo.** OASIS-1 is ~50 GB and requires agreeing to its data use
terms — request access from [the OASIS project][oasis] directly.

Notebook outputs are stripped from version control (`nbstripout`-style), which is why the
notebooks render without saved charts. All reported metrics are preserved in the tables
above. It also keeps the repo at ~1 MB instead of ~137 MB — most of that bloat was Colab
caching the entire TensorBoard web app as base64 inside cell metadata.

---

## Stack

PyTorch · PyTorch Lightning · torchvision (pretrained weights) · Optuna (hyperparameter
search) · torchmetrics + scikit-learn (metrics) · nibabel (NIfTI volume loading) ·
TensorBoard

---

## Credits

A team project for **CS231n (Convolutional Neural Networks for Visual Recognition)**,
2024. Contributors, per the git history:

- **Siya Goel** — [@siyagoel](https://github.com/siyagoel)
- **Nikhil Sharma**
- **Zhi Zheng** — [@celia-zheng](https://github.com/celia-zheng)

Originally developed at [siyagoel/cs231n](https://github.com/siyagoel/cs231n); this repo
is derived from that work.
