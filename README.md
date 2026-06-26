# Semi-MoE: Mixture-of-Experts meets Semi-Supervised Histopathology Segmentation

## Overview 
This repository contains a modular semi-supervised Mixture-of-Experts framework for histopathology image segmentation. The framework combines multiple task-specific experts to learn complementary structural information from both labeled and unlabeled images. The current implementation includes four experts: 
- Segmentation expert for gland region prediction 
- Signed Distance Function expert for spatial distance information 
- Boundary expert for gland contour localization 
- Skeleton-Aware Distance Transform expert for internal structure and connectivity 
The expert features are combined using the Multi-Task Spatial Channel Mixture module, which produces task-specific routing weights at each spatial location. 
The framework also includes RECAP, a dynamic loss-balancing strategy that adjusts task weights according to their relative optimization progress. 
## Framework 
![Overview of the proposed framework](pipeline.png) 
The proposed framework contains three main components: 1. A multi-expert architecture for learning complementary geometric representations 2. A spatial gating module for per-pixel expert routing and feature fusion 3. A dynamic task-balancing strategy for multi-task optimization
---

## Data Preparation

### 1. Download the Datasets
- **GlaS dataset**: [Download Here](https://datasets.activeloop.ai/docs/ml/datasets/glas-dataset/)
- **CRAG dataset**: [Download Here](https://opendatalab.com/OpenDataLab/CRAG/tree/main)
- **PGland dataset**: [Download Here](https://data.mendeley.com/datasets/h8bdwrtnr5/1)

### 2. Organize the Dataset in the Following Structure
```bash
 dataset/
 ├── GlaS
 │    ├── train_sup_85
 │    │    ├── image
 │    │    │    ├── 1.tif
 │    │    │    ├── 2.tif
 │    │    │    └── ...
 │    │    └── mask
 │    │         ├── 1.png
 │    │         ├── 2.png
 │    │         └── ...
 ├── CRAG
 │    ├── train_sup_35
 │    │    ├── image
 │    │    └── mask
 │    ├── train_unsup_138
 │    │    ├── image
 │    │    └── mask
 │    │         ├── 1.png
 │    │         ├── 2.png
 │    │         └── ...
 ├── PGland
 │    ├── train_sup_200
 │    │    ├── image
 │    │    └── mask
 │    ├── train_unsup_800
 │    │    ├── image
 │    │    └── mask
 │    └── val
 │         ├── image
 │         └── mask
 
```

---

## Training and Testing

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train.py
```

### 3. Test the Model
Load your checkpoint and run:
```bash
python test.py
```
