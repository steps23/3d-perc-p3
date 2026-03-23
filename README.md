# NuScenes Camera–LiDAR Fusion for 3D Perception

Python and Jupyter-based project for **multimodal 3D perception with camera–LiDAR fusion**, developed in **February 2025**.

This repository contains a compact experimental workflow built on the **NuScenes v1.0-mini** dataset. The project extracts visual features from front-camera images with a Vision Transformer, encodes LiDAR point clouds with a PointNet-style network implemented with PyTorch Geometric, fuses the two modalities into a shared embedding, and trains multi-label classifiers to compare **fused**, **LiDAR-only**, and **camera-only** representations.

The repository is organized as a **single-notebook research project** with an accompanying PDF report rather than as a packaged Python library.

---

## Project Overview

The main objective of the project is to evaluate how different sensor representations contribute to scene understanding in a multimodal 3D perception setting.

The notebook performs the following steps:

1. **NuScenes initialization**
   - loads the `v1.0-mini` split from a local NuScenes installation;
   - iterates through the dataset samples.

2. **Camera feature extraction**
   - loads `CAM_FRONT` images;
   - processes them with `google/vit-base-patch16-224`;
   - extracts the `[CLS]` token as the image embedding.

3. **LiDAR feature extraction**
   - loads `LIDAR_TOP` point clouds;
   - builds a KNN graph on the point coordinates;
   - encodes the point cloud with a PointNet-style encoder based on `PointNetConv`.

4. **Multimodal fusion**
   - concatenates image and LiDAR embeddings;
   - applies a small fully connected fusion layer to produce a fused representation.

5. **Label construction**
   - collects the annotation categories associated with each NuScenes sample;
   - converts them into a multi-label binary vector.

6. **Classifier training**
   - trains one classifier on fused embeddings;
   - trains one classifier on LiDAR-only embeddings;
   - trains one classifier on camera-only embeddings.

7. **Evaluation**
   - computes micro-averaged F1 score on the test split;
   - repeats the train/validation/test procedure across many randomized splits and computes average F1 scores for the three representations.

---

## Repository Structure

```text
3d-perc-p3/
├── .gitattributes
├── project3.ipynb
└── project3_3d_perc_report.pdf
```

This repository does not include nested source folders. All project material is stored at the repository root.

---

## File-by-File Analysis

### `.gitattributes`

This file enables Git text normalization through automatic end-of-line handling.

Content:
```gitattributes
* text=auto
```

Its role is purely repository-level and does not affect the machine-learning workflow directly.

---

### `project3.ipynb`

This is the core file of the repository and contains the full experimental pipeline.

The notebook is composed entirely of code cells and includes:

#### 1. Imports and dataset initialization
The notebook imports:
- `nuscenes-devkit` components for dataset access;
- `transformers` for the Vision Transformer model and image processor;
- `torch` and `torch.nn.functional`;
- `torch_geometric` for point-cloud neighborhood construction and convolution;
- `scikit-learn` for dataset splitting and F1 computation;
- `matplotlib` for loss plotting;
- `PIL`, `numpy`, and `tqdm` for image loading, numerical processing, and progress tracking.

It initializes:
- `NuScenes(version='v1.0-mini', dataroot='../../3Dperc_p2/nuscenes', verbose=True)`

This means the notebook expects a local NuScenes installation in a relative filesystem path.

#### 2. `PointNetEncoder` class
The notebook defines a custom `PointNetEncoder` implemented with PyTorch Geometric.

Main characteristics:
- two `PointNetConv` layers;
- local multilayer perceptrons for point processing;
- a final linear projection to a **256-dimensional LiDAR embedding**;
- global max pooling across the point features.

This encoder is used to transform raw LiDAR point clouds into a fixed-length representation.

#### 3. `process_sample_with_embeddings(...)`
This function processes one NuScenes sample and returns:
- a fused embedding;
- a LiDAR embedding;
- a camera embedding.

Internally, it:
- reads the `CAM_FRONT` image;
- converts the image to RGB;
- processes it with `ViTImageProcessor`;
- extracts the image embedding from the Vision Transformer output;
- reads the `LIDAR_TOP` point cloud;
- keeps the first three coordinates of the points;
- builds a KNN graph with `k=22`;
- encodes the point cloud with the custom PointNet encoder;
- concatenates image and LiDAR embeddings;
- produces the final fused embedding through a small feed-forward fusion layer.

The function is wrapped in a `try/except` block so problematic samples can be skipped during processing.

#### 4. `Classifier` class
The notebook defines a feed-forward classifier used for all three experiments.

Architecture:
- linear layer from input size to 256;
- ReLU;
- linear layer from 256 to 128;
- ReLU;
- linear layer from 128 to the number of target categories.

The classifier outputs logits and is trained with `BCEWithLogitsLoss`, which is consistent with the notebook’s multi-label formulation.

#### 5. Vision and fusion initialization
The notebook loads:
- `google/vit-base-patch16-224`
- `ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")`

It also defines:
- one LiDAR encoder instance;
- one fusion layer that maps the concatenated image/LiDAR features to a **128-dimensional fused embedding**.

#### 6. Embedding extraction loop
The notebook iterates over all samples in `nusc.sample` and, for each processed sample:
- stores the fused embedding;
- stores the LiDAR embedding;
- stores the camera embedding;
- reads all annotation categories for the sample;
- collects the unique categories into a per-sample label set.

The executed notebook output shows:
- **404 processed samples**
- **18 unique categories**
- fused embedding shape `(404, 128)`
- label matrix shape `(404, 18)`

The notebook also stores separate arrays for:
- fused embeddings;
- LiDAR embeddings;
- camera embeddings;
- multi-label targets.

#### 7. Train/validation/test split
The notebook uses `train_test_split` from scikit-learn to build:
- a train set;
- a validation set;
- a test set.

This split is performed for:
- fused embeddings;
- LiDAR embeddings;
- camera embeddings.

It then converts all arrays into PyTorch tensors and wraps them into `TensorDataset` and `DataLoader` objects.

#### 8. Fused-model training
The first training section fits the classifier on fused embeddings using:
- `BCEWithLogitsLoss`
- `Adam`
- learning rate `1e-3`
- `75` epochs
- batch size `32`

The notebook stores:
- training loss values;
- validation loss values;
- a loss plot generated with Matplotlib.

#### 9. Fused-model evaluation
After training, the notebook:
- applies sigmoid to the logits;
- thresholds predictions at `0.5`;
- computes a **micro F1 score** on the test set.

#### 10. LiDAR-only training and evaluation
A second classifier is trained on LiDAR embeddings only, with the same general structure:
- train/validation loops;
- loss tracking;
- loss plot;
- test-time micro F1 evaluation.

#### 11. Camera-only training and evaluation
A third classifier is trained on camera embeddings only, again with:
- train/validation loops;
- loss tracking;
- loss plot;
- test-time micro F1 evaluation.

#### 12. Repeated randomized evaluation
The notebook includes a large repeated-evaluation section that:
- runs the train/validation/test workflow multiple times with different random seeds;
- stores the F1 score for fused, LiDAR-only, and camera-only models;
- computes the average F1 score for each representation at the end.

The executed notebook output prints averaged F1 values for:
- fusion;
- LiDAR;
- camera.

This section is designed to compare the three representation strategies more robustly than with a single train/test split.

#### 13. Output artifacts inside the notebook
The saved notebook contains execution outputs such as:
- NuScenes loading logs;
- training/validation loss histories;
- plotted loss curves;
- printed test F1 scores;
- printed average F1 scores across repeated runs.

---

### `project3_3d_perc_report.pdf`

This file is the project report document stored in PDF format.

Based on the repository structure and naming, it serves as the written report associated with the notebook implementation. It is included as a project artifact alongside the code notebook.

---

## Method Summary

At a high level, the project compares three representation pipelines:

### 1. Camera-only pipeline
- input: `CAM_FRONT` image
- encoder: Vision Transformer
- representation: image embedding
- classifier: feed-forward neural network

### 2. LiDAR-only pipeline
- input: `LIDAR_TOP` point cloud
- encoder: PointNet-style graph-based encoder
- representation: LiDAR embedding
- classifier: feed-forward neural network

### 3. Fused camera–LiDAR pipeline
- inputs: camera image + LiDAR point cloud
- encoders: Vision Transformer + PointNet-style encoder
- fusion: concatenation + linear projection
- representation: fused embedding
- classifier: feed-forward neural network

The label space is **multi-label**, not single-label: each NuScenes sample can contain multiple annotation categories at the same time.

---

## Dependencies

Based on the notebook imports, the project relies on the following main packages:

- `nuscenes-devkit`
- `transformers`
- `torch`
- `torch-geometric`
- `scikit-learn`
- `numpy`
- `matplotlib`
- `Pillow`
- `tqdm`

A working environment must also provide access to the **NuScenes v1.0-mini** dataset at the path expected by the notebook.

---

## Expected Data Layout

The notebook is configured to load NuScenes from:

```python
../../3Dperc_p2/nuscenes
```

Before running the notebook, this relative path should point to a valid local NuScenes installation.

The workflow uses the following NuScenes channels:
- `CAM_FRONT`
- `LIDAR_TOP`

---

## Execution Notes

This repository is notebook-centric. A typical usage flow is:

1. install the required Python dependencies;
2. prepare a local NuScenes v1.0-mini dataset;
3. update the `dataroot` path if needed;
4. open `project3.ipynb`;
5. run the notebook cells in order.

The notebook already contains stored outputs from a previous execution, including loading logs, loss plots, and F1-score summaries.

---

## Suggested Repository Name

A more descriptive repository name would be:

**`nuscenes-camera-lidar-fusion-classification`**

Other valid alternatives:
- `nuscenes-multimodal-scene-classification`
- `camera-lidar-fusion-3d-perception`
- `vit-pointnet-nuscenes-fusion`

---

## About / Short Description

**NuScenes v1.0-mini project for camera–LiDAR fusion, ViT and PointNet embeddings, multi-label classification, and F1-based comparison in Jupyter.**

---

## Notes

- The repository currently stores the code in a single notebook rather than in a modular package structure.
- The PDF report is included directly at the root level.
- The repository language distribution is shown by GitHub as entirely Jupyter Notebook because the implementation is contained in `project3.ipynb`.
