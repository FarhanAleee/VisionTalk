# VisionTalk

VisionTalk is a Python image-captioning project that combines a pretrained MobileNetV2 visual encoder with an LSTM text decoder and presents the workflow through a multi-page Streamlit interface.

## Overview

The project demonstrates an encoder-decoder approach to image captioning:

- **Encoder:** MobileNetV2 extracts visual features from 224 x 224 RGB images.
- **Feature projection:** A linear layer and batch normalization project features to a 256-dimensional embedding.
- **Decoder:** A 256-dimensional embedding layer and 512-unit LSTM generate caption tokens with greedy decoding.
- **Training:** PyTorch, cross-entropy loss, and Adam support caption-model training on Flickr8k-style data.
- **Interface:** Streamlit provides project information, image upload, caption generation, and a demo gallery.

## Implemented Features

- MobileNetV2-based image feature extraction with frozen encoder weights
- LSTM-based sequence generation
- Greedy word-by-word caption generation
- Caption cleaning, frequency-based vocabulary creation, and train/test splitting
- PyTorch `Dataset`/`DataLoader` training pipeline
- Best-loss and latest checkpoint saving
- Image upload and downloadable generated captions
- Caption post-processing for basic grammar and presentation cleanup
- Static demo-gallery presentation
- About and project-architecture information pages
- CPU/CUDA device selection in the training script

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python |
| Deep learning | PyTorch, TorchVision |
| Visual encoder | MobileNetV2 |
| Sequence decoder | LSTM |
| Web interface | Streamlit |
| Image processing | Pillow |
| Numerics and training utilities | NumPy, tqdm |
| Dataset | Flickr8k-format image and caption files |
| Documentation | Markdown, Mermaid |

## System Architecture

```mermaid
flowchart LR
    A[User] --> B[Streamlit Web App]
    B --> C[Image Upload / JPG or PNG]
    C --> D[Resize to 224 x 224]
    D --> E[ImageNet Normalization]
    E --> F[MobileNetV2 Feature Extractor]
    F --> G[Adaptive Pooling]
    G --> H[256-Dimensional Feature Projection]
    H --> I[LSTM Decoder]
    J[processed_data.pkl] --> K[Vocabulary and Split Mappings]
    K --> I
    I --> L[Greedy Token Generation]
    L --> M[Caption Cleanup]
    M --> B

    N[Flickr8k Dataset] --> O[download_data.py]
    O --> P[data/]
    P --> Q[preprocess.py]
    Q --> J
    J --> R[train.py]
    R --> S[PyTorch Encoder-Decoder Model]
    S --> T[checkpoints/best_model.pth]
    S --> U[checkpoints/latest_model.pth]
```

## Project Structure

```text
.
├── app.py                       # Streamlit landing page
├── pages/
│   ├── 1_Caption_Generator.py   # Upload and caption-generation page
│   ├── 2_About.py               # Architecture and project details
│   └── 3_Demo_Gallery.py        # Static Flickr8k demo gallery
├── model.py                     # MobileNetV2 encoder and LSTM decoder
├── preprocess.py                # Caption cleaning and vocabulary preparation
├── train.py                     # PyTorch training and checkpoint logic
├── download_data.py             # Flickr8k download and extraction utility
├── processed_data.pkl           # Existing preprocessed data artifact
├── test_setup.py                # Dependency and model-architecture checks
├── install_all.py               # Automated dependency installer
├── QUICKSTART.py                # Terminal quick-start information
├── PROJECT_REPORT.md            # Existing academic/project report
├── requirements.txt             # Python packages
└── .gitignore                   # Publishing exclusions
```

> No inference script is currently present in this repository. Caption generation is implemented in the Streamlit pages and model class.

## Installation

### 1. Clone the repository

```powershell
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

The CPU-oriented installer is available as:

```powershell
python install_all.py
```

Alternatively, install the package list and PyTorch separately:

```powershell
python -m pip install -r requirements.txt
python -m pip install torch torchvision
```

For a PyTorch build selected for a specific GPU/platform, use the configuration command from the official PyTorch installation page.

## Dataset Preparation

The project is designed for the Flickr8k dataset:

```powershell
python download_data.py
python preprocess.py
```

The download utility retrieves the Flickr8k image and text archives and extracts them under `data/`. Preprocessing reads:

- `data/Flickr8k.token.txt`
- `data/Flickr_8k.trainImages.txt`
- `data/Flickr_8k.testImages.txt`

If split files are unavailable, `preprocess.py` creates an 80/20 image split and saves `processed_data.pkl`.

## Training

Training is configured in `train.py`:

```powershell
python train.py
```

The script uses:

- Cross-entropy loss with `<PAD>` ignored
- Adam optimizer
- Learning rate `0.001`
- Batch size `32`
- 10 epochs by default
- CPU or CUDA, based on availability
- Best and latest checkpoints under `checkpoints/`

## Running the Web Interface

After installing dependencies and providing a trained checkpoint:

```powershell
streamlit run app.py
```

The caption-generator and demo-gallery pages require data and/or a checkpoint as described by their UI messages.

## Setup Check

```powershell
python test_setup.py
```

This check verifies package imports, PyTorch availability, and a dummy forward pass through the model architecture. It does not train or evaluate the model.

## Repository Evidence and Portfolio Status

The repository contains source code and one existing `processed_data.pkl` artifact. The following should not be represented as verified without additional project files:

- Accuracy or BLEU scores
- Captions produced by a trained checkpoint
- Evaluation graphs or training-loss curves
- Screenshots or recorded demos
- Presence of a trained model checkpoint

The demo-gallery captions are defined as static curated strings in the source and are not evidence of model-generated predictions.
