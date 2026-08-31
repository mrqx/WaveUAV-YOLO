# WaveUAV-YOLO: A Lightweight Architecture for UAV Object Detection

Official PyTorch implementation of the paper 
**"WaveUAV-YOLO: A Lightweight Architecture for UAV Object Detection with Frequency-Domain Edge Preservation and Stable Gradient Fusion"** (Currently under review at *Remote Sensing*
).

This project is built upon the excellent [
YOLOv13](https://github.com/iMoonLab/yolov13
) framework. We sincerely thank the original authors for their great open-source work!

---

## 🚀 Introduction

In UAV aerial images, scale variation and dense clustering cause lightweight detectors to lose high-frequency edges and suppress weak features during downsampling and fusion. 
**WaveUAV-YOLO**
 introduces:
1. **WHFD (Wavelet High-Frequency Downsampling)**
: Preserves sub-pixel edges using Haar wavelet decomposition.
2. **C2f_AMSB
**: Handles anisotropic (elongated) targets without lossy dimensionality compression.
3. **
FFM_Concat**
: Maintains weak signals via mean-based channel weighting to prevent gradient suppression.

## 🛠️ Installation

**1. Clone the repository**
```bash
git clone [https://github.com/](https://github.com/)<你的GitHub用户名>/WaveUAV-YOLO.git
cd WaveUAV-YOLO
2. Create a Conda environment and install dependencies
Bash

conda create -n waveuav python=3.10 -y
conda activate waveuav

# Install PyTorch (Update cu121 to match your CUDA version)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)

# Install required dependencies
pip install -r requirements.txt

# Install the modified ultralytics package in development mode
pip install -e .
📦 Pre-trained Models
We provide the pre-trained model evaluated on the VisDrone2019 dataset. Please download it and place it in the weights/ directory.
Model
mAP@0.5
Params (M)
GFLOPs
Weights
WaveUAV-YOLO
33.5
11.70
30.6
best.pt
## 🚀 Quick Start

Our repository provides simple, ready-to-run Python scripts. You don't need complex command-line arguments.

### Validation & FPS Test
We provide a highly customized evaluation script (
`val_fps.py`
) to calculate standard academic metrics and end-to-end inference latency (Preprocess + Inference + Postprocess).
1. Open `val_fps.py`
.
2.
 Ensure the paths point to your downloaded weights and dataset:
   ```python
   model_path = r"./weights/best.pt"
   data_path = r"./ultralytics/cfg/datasets/VisDrone.yaml"
Run the script:
Bash
下载代码
复制代码
python val_fps.py
Training
To reproduce our training results on the VisDrone2019 dataset:
Open train.py.
Verify the paths and hyperparameters (default: epochs=300, batch=16):
Python
下载代码
复制代码
model_yaml_path = r"./ultralytics/cfg/models/addv13/waveuav-yolo.yaml" 
data_yaml_path = 
r"./ultralytics/cfg/datasets/VisDrone.yaml"
Start training:
Bash
下载代码
复制代码
python train.py