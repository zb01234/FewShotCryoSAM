# 🚀 FewShotCryoSAM

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)
![CryoEM](https://img.shields.io/badge/Cryo--EM-Particle%20Picking-orange.svg)
![SAM3](https://img.shields.io/badge/Foundation%20Model-SAM3-purple.svg)

**Few-Shot Learning for Single-Particle Cryo-EM Particle Picking Based on SAM3-Adapter**

</div>

---

## 📖 Overview

FewShotCryoSAM is a few-shot learning framework for single-particle Cryo-EM particle picking based on SAM3-Adapter. It can rapidly adapt to new datasets using only a small number of training samples (typically a few images).

The overall pipeline consists of four stages:

### 1️⃣ Preprocessing

The input micrographs are first preprocessed to enhance particle visibility and provide better inputs for the foundation model, Segment Anything Model v3 (SAM3).

The preprocessing pipeline follows the implementation in:

🔗 https://github.com/zb01234/VMPicker

---

### 2️⃣ SAM3 Image Encoder

The preprocessed images are fed into the SAM3 image encoder augmented with lightweight Adapter modules.

* The backbone Transformer blocks of SAM3 are frozen.
* Only the lightweight Adapter modules are trained.
* Significantly reduces the number of trainable parameters.
* Preserves the strong representation capability of the foundation model.

---

### 3️⃣ SAM3 Mask Decoder

The encoded features are then passed to the SAM3 mask decoder.

The mask decoder and Adapter modules are jointly optimized to generate accurate particle segmentation masks.

---

### 4️⃣ Post-processing

The predicted segmentation masks are converted into:

* 📍 Particle center coordinates
* 📄 STAR files
* 📊 Visualization results

which can be directly used in downstream Cryo-EM reconstruction workflows.

---

## 📂 Example Dataset

### data-8

This dataset is constructed from several high-quality annotated datasets selected from the cryoPPP benchmark.

It contains five different protein datasets.

For each CryoPPP-ID dataset, 8 images are randomly selected for each split:

| Split | Images |
| ----- | ------ |
| Train | 8      |
| Valid | 8      |
| Test  | 8      |

All images have been processed using the preprocessing pipeline described above.

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/zb01234/FewShotCryoSAM.git

cd FewShotCryoSAM
```

### 2. Create and Activate Conda Environment

```bash
conda create -n fewshotcryosam python=3.10

conda activate fewshotcryosam
```

### 3. Install Dependencies

If some dependencies are not included in `requirements.txt`, please install them manually.

```bash
pip install -r requirements.txt
```

### 4. Download SAM3 Checkpoint

Download the SAM3 pretrained weight file:

```text
sam3.pt
```

and place it in:

```text
pretrained/
```

Reference:

🔗 https://huggingface.co/facebook/sam3

---

## 🚀 Training

Before training, please configure all required paths in `train.py`.

### Multi-GPU Training

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run train.py --nnodes 1 --nproc_per_node 4 --config [CONFIG_PATH]
```

### Single-GPU Example

```bash
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.run --nnodes 1 --nproc_per_node 1 train.py
```

---

## 🧪 Testing

Before testing, please configure all required paths and parameters in `test.py`.

Run:

```bash
python test.py
```

---

## 📈 Visualization Results

### Particle Picking Results with 8 Training Samples

<p align="center">
  <img src="results.jpg" width="900">
</p>

---

### Comparison Between 4-shot and 8-shot Training

<p align="center">
  <img src="fewshot_comparison.png" width="900">
</p>

---

## 🙏 Acknowledgements

We sincerely thank the authors of the following excellent open-source projects:

### SAM3-Adapter

🔗 https://github.com/tianrun-chen/SAM-Adapter-PyTorch

### CryoFSL

🔗 https://github.com/biplabpoudel25/CryoFSL

### VMPicker

🔗 https://github.com/zb01234/VMPicker

### cryoPPP

🔗 https://github.com/BioinfoMachineLearning/cryoppp

Their contributions have greatly inspired and supported this work.

---

## ⭐ Support

If you find this project helpful for your research, please consider giving it a ⭐ Star.

Your support is greatly appreciated and motivates us to continue improving the project.
