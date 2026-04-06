![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Sentinel-2](https://img.shields.io/badge/Sentinel--2-0051BA?style=for-the-badge&logo=esa&logoColor=white)

# Satellite Image Segmentation using U-Net (Deep Learning)
---
**Authors:** Anthony EVRARD & Venslee MERILAN  
**Academic Year:** Master IGAST 2025-2026  
**Field:** Remote Sensing & Deep Learning applied to Geospatial Data

---

## 📌 Project Overview
This project implements a Convolutional Neural Network (**U-Net**) for the semantic segmentation of **Sentinel-2** satellite imagery. The primary objective is to classify every pixel in the image according to the **CORINE Land Cover** (Level 1) nomenclature.



## 🛠️ Technical Stack
* **Framework:** PyTorch
* **Data Processing:** Rasterio, GeoPandas, Numpy, Zarr
* **Visualization:** Matplotlib
* **Metrics:** Scikit-learn (Precision, Recall, F1-score)

---

## 🚀 Pipeline Workflow

### 1. Pre-processing & Normalization
The workflow begins by extracting Sentinel-2 bands (B2, B3, B8). Data is globally normalized using mean and standard deviation to ensure faster convergence during the deep learning phase.
* **Normalization Formula:** $$z = \frac{x - \mu}{\sigma}$$
* **Stacking:** Creation of multi-band images in `(H, W, 3)` format.

### 2. Rasterization & Label Alignment
Ground truth data (CORINE Shapefile) is rasterized and reprojected to **EPSG:32631** (UTM) to match the exact geometry and resolution of the Sentinel-2 tiles.

### 3. Dataset Creation (Patching)
Large-scale satellite tiles are tiled into **256x256 pixel** patches. 
* **Filtering:** Empty patches (no CORINE data) are automatically discarded.
* **Data Split:** The dataset is divided into:
    * **70%** Training
    * **15%** Validation (Evaluation during training)
    * **15%** Test (Final evaluation)

### 4. Model Architecture: U-Net
We utilize a classic **U-Net** architecture consisting of:
* **Encoder (Contracting path):** Captures context through convolutions and max pooling.
* **Bottleneck:** Deep feature extraction.
* **Decoder (Expanding path):** Reconstructs spatial resolution using *skip connections* to preserve fine-grained edge details.

---

## 📈 Training & Results

The model is trained using **CrossEntropyLoss** and the **Adam** optimizer ($lr=1e-4$).

### Epoch Optimization
Initial testing over 30 epochs showed that the optimal convergence point (minimum validation loss) occurred around **15 epochs**. The final model was re-trained for 15 epochs to prevent overfitting.

### Performance on Test Set
Final metrics calculated on unseen test data:

| Metric | Score |
| :--- | :--- |
| **Precision** | *[Insert your score here, e.g., 0.82]* |
| **Recall** | *[Insert your score here, e.g., 0.79]* |
| **F1-Score** | *[Insert your score here, e.g., 0.80]* |

---

## 📂 Code Structure
* `ZarrImageDataset`: Custom PyTorch class for efficient reading of compressed Zarr data.
* `UNet`: PyTorch implementation of the model architecture.
* `Training Loop`: Full cycle with `train_loss` and `val_loss` monitoring.
* `Evaluation`: Inference on the test set and Sklearn metrics calculation.

---

## 💻 Installation
```bash
# Core dependencies
pip install torch rasterio geopandas zarr scikit-learn matplotlib
```

---
