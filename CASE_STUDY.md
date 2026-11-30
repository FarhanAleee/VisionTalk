# VisionTalk — AI Image Captioning System

## Project Summary

VisionTalk is a Python deep-learning project that explores automatic image description through a CNN-LSTM encoder-decoder architecture. The project provides a Streamlit interface for users to upload images and generate captions, alongside scripts for data preparation and model training.

**Primary technologies:** Python, PyTorch, TorchVision, MobileNetV2, LSTM, Streamlit, Pillow

**Project type:** Deep-learning prototype and interactive web application

## The Problem

Creating a textual description for an image requires the software to recognize visual content and express that content as a coherent sequence of words. VisionTalk combines computer-vision feature extraction with language-sequence generation in a single end-to-end workflow.

## Solution

The implementation separates the project into a preprocessing pipeline, a model definition, a training pipeline, and a multi-page web interface.

### Visual Encoder

The encoder uses MobileNetV2 pretrained on ImageNet. Its classifier is excluded, adaptive average pooling converts the feature map to a fixed vector, and a linear projection produces a 256-dimensional representation. The MobileNetV2 feature extractor parameters are frozen.

### Text Decoder

An embedding layer converts caption tokens to 256-dimensional vectors. An LSTM with a 512-unit hidden state processes the visual feature and text sequence, while a linear output layer produces vocabulary scores for the next word. Caption generation uses greedy decoding and stops at the end-sequence token or after a configured maximum length.

### Web Experience

The Streamlit application includes:

- A landing page with project overview and workflow
- A caption-generator page with JPG/PNG upload
- Humanized caption post-processing
- Caption text download
- An about page with architecture and dataset details
- A demo gallery using curated static example captions

## Architecture

```mermaid
flowchart TD
    A[User Upload] --> B[Streamlit Caption Page]
    B --> C[RGB Conversion]
    C --> D[Resize and Normalize]
    D --> E[MobileNetV2 Encoder]
    E --> F[Feature Pooling]
    F --> G[256-D Feature Vector]
    G --> H[LSTM Decoder]
    I[Vocabulary Mappings] --> H
    H --> J[Greedy Caption Generation]
    J --> K[Grammar Cleanup]
    K --> L[Caption Display and Download]
```

## Dataset and Processing

The project is designed around Flickr8k-format captions and image files:

- Image archives are downloaded with `download_data.py`.
- `preprocess.py` removes punctuation, converts text to lowercase, and adds start/end sequence tokens.
- Words occurring at least five times are eligible for the vocabulary.
- `<PAD>` and `<UNK>` tokens are included.
- Image splits are loaded from Flickr8k split text files when available.
- Otherwise, the script creates an 80/20 split.
- Preprocessed captions, mappings, splits, and configuration are saved to `processed_data.pkl`.

## Training Workflow

`train.py` provides a configurable PyTorch training loop:

- 224 x 224 image resizing
- ImageNet normalization
- Caption padding and integer encoding
- Teacher-forcing inputs
- Cross-entropy loss
- Adam optimization
- CPU or CUDA execution
- Best-loss and latest checkpoints

The default source configuration trains for 10 epochs with a batch size of 32 and a learning rate of 0.001.

## Deliverables

- MobileNetV2 + LSTM model implementation
- Flickr8k preprocessing utilities
- Training script and checkpoint support
- Multi-page Streamlit application
- Image upload and caption-download experience
- Demo gallery
- Setup and test utilities
- Project documentation

## Evidence and Verification Notes

The source repository does not include:

- A trained model checkpoint
- Training logs or recorded epoch-loss histories
- Training and validation graph images
- BLEU or other evaluation results
- Application screenshots
- A model-generated output file

The existing `processed_data.pkl` file is an available preprocessed data artifact. The static demo captions in `3_Demo_Gallery.py` describe sample Flickr8k data but are not evidence of model-generated results.

Accordingly, this case study makes no accuracy, speed, BLEU, parameter-count, or quality claims that cannot be independently verified from source code and files.

## Portfolio Use

Recommended portfolio presentation:

- **Project role:** Deep-learning and application development
- **My contribution:** Implemented or organized the encoder-decoder architecture, preprocessing workflow, training pipeline, and Streamlit interface in the existing repository
- **Key skills demonstrated:** PyTorch, computer vision, sequence modeling, Python data pipelines, Streamlit UI development
- **Supporting evidence:** Architecture source, preprocessing script, training implementation, web application, and existing project report

Add application screenshots or a short demonstration video only after running the project and clearly labeling generated outputs. Add verified metrics only after performing and documenting model evaluation.
