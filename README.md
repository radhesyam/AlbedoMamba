# AlbedoMamba: Albedo Recovery Guided Context-Aware Dynamic Cross-Gated Spatial-Spectral Mamba for Hyperspectral Remote Sensing Image Classification

## Description 
Project Description

AlbedoMamba is an advanced deep learning framework designed for hyperspectral image (HSI) classification. It integrates albedo recovery guidance with a Context-Aware Dynamic Cross-Gated Spatial-Spectral Mamba architecture to improve spatial and spectral feature learning.

Key Features:
- Albedo-Guided Feature Learning: Utilizes albedo recovery to enhance spatial feature representation.
- Spatial-Spectral Feature Extraction: Effectively captures spatial and spectral dependencies in hyperspectral data.
- Context-Aware Learning: Exploits contextual information to improve feature discrimination.
- Dynamic Cross-Gating: Adaptively combines spatial and spectral features for improved classification.
- Mamba Architecture: Leverages state-space modeling for efficient long-range dependency learning.
- Hyperspectral Classification: Evaluates performance on benchmark HSI datasets.

## Dataset Information
Place these beside the notebook, or edit the paths and keys in section 1:
- `Indian_pines_corrected.mat` (key `indian_pines_corrected`, H × W × Bands)
- `Indian_pines_gt.mat` (key `indian_pines_gt`, H × W, 0 = unlabeled)

## Code Information 
| File | Purpose |
|---|---|
| `cross_gated_ss_mamba.ipynb` | Data loading, model, training, evaluation |
| `albedo_recovery.py` | Retinex-style albedo recovery |

**Setup**
```bash
pip install numpy scipy torch scikit-learn matplotlib jupyter
# Optional, CUDA only: faster Mamba
pip install mamba-ssm causal-conv1d
```
Without `mamba_ssm`, the notebook uses a plain PyTorch Mamba-style block (much slower).

## Usage Instructions
To use the proposed AlbedoMamba framework, first clone or download this GitHub repository and install the required Python dependencies using pip install -r requirements.txt. Download the required hyperspectral datasets (Indian Pines, Pavia University, or Salinas) and place the dataset files in the specified data directory. Open cross_gated_ss_mamba.ipynb using Jupyter Notebook or JupyterLab, configure the dataset paths and training parameters as required, and execute all cells sequentially. The notebook performs data preprocessing, albedo recovery, spectral-spatial feature extraction, Mamba-based feature learning, cross-gated feature fusion, model training, and classification. Finally, evaluate the classification performance using Overall Accuracy (OA), Average Accuracy (AA), and Kappa coefficient, and visualize the generated classification maps. 
**Run**
```bash
jupyter notebook cross_gated_ss_mamba.ipynb
```
Run all cells in order.

**Pipeline**
1. Albedo recovery, then per-band standardization
2. Dual branch embedding (1×1 spectral + 3×3 depthwise spatial) → H_de
3. Spectral Mamba → H_spe; Spatial Mamba → H_spa
4. Cross-gated fusion → H_fus = gated H_spa + gated H_spe + H_de
5. 1×1 segmentation head

**Default settings**
| Setting | Value |
|---|---|
| Split per class (train / val / test) | about 10% / 10% / 80% |
| Embedding size / channel groups | 64 / 8 |
| Crop / batch | 32 / 8 |
| Epochs / steps per epoch | 50 / 20 |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-2 |
| Seed | 42 |

**Outputs**
- `best_model.pt`: weights with the best validation OA
- `classification_map.png`: ground truth and prediction on labeled pixels
- Test OA, AA, Kappa and per-class report (printed)

**Notes and limitations**
- The albedo method is an assumption, since the architecture diagram does not specify one.
- A 1×1 convolution follows the depthwise convolution to match the embedding size.
- The random pixel split lets training context overlap test pixels, so accuracy is likely optimistic. Also report a spatially disjoint split.
- The spectral Mamba sequence is over groups of learned channels, not ordered wavelengths.
- Tested only on a small synthetic cube with shortened training and the fallback block. No real-data results yet.
## Requirements
Python >= 3.8
numpy
scipy
scikit-learn
matplotlib
torch
torchvision
h5py
spectral
einops
tqdm

## Methodology
The proposed AlbedoMamba methodology uses an albedo recovery mechanism to enhance spatial information from hyperspectral images, followed by a context-aware dynamic cross-gated spatial-spectral Mamba network to extract and integrate spectral and spatial features. The cross-gating mechanism enables effective interaction between spatial and spectral representations, while the Mamba architecture captures long-range dependencies with computational efficiency. The learned features are then used for hyperspectral image classification to improve classification accuracy and feature representation.
![AlbedoMamba Architecture](architecture.png)
## Citation for Albedo recovery module
Kun Zhan, Haibo Wang, Yuange Xie, et al. "Albedo recovery for hyperspectral image classification," Journal of Electronic Imaging 26(4), 043010 (26 Jul 2017) https://doi.org/10.1117/1.JEI.26.4.043010
## License & Contribution Guidelines 
Not Applicable
