# IMAGE CAPTIONING USING DEEP LEARNING
## AI-Powered Automatic Image Description Generation

---

**Student Name:** [Your Name]  
**Course:** Deep Learning  
**Institution:** [Your Institution]  
**Date:** January 11, 2026  
**Project Repository:** VisionTalk - Image Captioning System

---

## ABSTRACT

This project presents an end-to-end implementation of an automated image captioning system using deep learning techniques. The system employs a CNN-LSTM encoder-decoder architecture to generate natural language descriptions of images. Built with PyTorch and optimized for CPU-based inference, the model achieves real-time caption generation suitable for resource-constrained environments. The system is deployed as an interactive web application using Streamlit, demonstrating practical applicability for educational and research purposes.

**Keywords:** Deep Learning, Image Captioning, CNN, LSTM, PyTorch, Computer Vision, Natural Language Processing

---

## 1. INTRODUCTION

### 1.1 Background

Image captioning represents a fundamental challenge at the intersection of Computer Vision and Natural Language Processing. The task requires understanding visual content and generating coherent natural language descriptions, combining convolutional neural networks for visual feature extraction with recurrent neural networks for sequence generation.

### 1.2 Objectives

The primary objectives of this project are:

1. Implement a lightweight CNN-LSTM architecture for image captioning
2. Train the model on the Flickr8k dataset with limited computational resources
3. Develop an intuitive web-based interface for real-world deployment
4. Achieve reasonable caption quality while maintaining CPU-only compatibility

### 1.3 Significance

This implementation demonstrates how modern deep learning techniques can be made accessible on standard consumer hardware, making AI technology available to students and researchers without access to expensive GPU infrastructure.

---

## 2. METHODOLOGY

### 2.1 Dataset

**Flickr8k Dataset** was selected for this project due to its manageable size and quality annotations:

- **Total Images:** 8,091 color images
- **Captions:** 5 captions per image (40,455 total)
- **Split:** 6,472 training / 1,619 test images (80-20 split)
- **Size:** ~1GB total download
- **Domain:** General photographs with diverse subjects (people, animals, objects, scenes)

**Preprocessing Steps:**
1. Caption cleaning: lowercase conversion, punctuation removal, special character handling
2. Vocabulary construction: 2,995 unique words (minimum frequency threshold: 5)
3. Special tokens: `<start>`, `<end>`, `<pad>`, `<unk>`
4. Image normalization: ResNet ImageNet statistics

### 2.2 Model Architecture

The system implements an **Encoder-Decoder architecture** with attention-free design for computational efficiency:

#### 2.2.1 Encoder (CNN)

- **Base Model:** MobileNetV2 (pretrained on ImageNet)
- **Modification:** Feature extraction only (without classification head)
- **Output:** 1280-dimensional feature vector
- **Projection:** Linear layer to 256-dimensional embedding space
- **Advantage:** 3.5M parameters, 10x lighter than ResNet50

```
Input Image (224×224×3)
    ↓
MobileNetV2 Features
    ↓
Adaptive Average Pooling
    ↓
Linear Projection (1280 → 256)
    ↓
Image Embedding (256-dim)
```

#### 2.2.2 Decoder (LSTM)

- **Embedding Dimension:** 256
- **Hidden Units:** 512
- **Layers:** 1 LSTM layer
- **Output:** Vocabulary size (~2,995 words)
- **Generation:** Greedy decoding (select max probability at each step)

```
<start> token
    ↓
Word Embedding (256-dim)
    ↓
Concatenate with Image Embedding
    ↓
LSTM (512 hidden units)
    ↓
Linear + Softmax (→ vocabulary)
    ↓
Predicted Word
```

#### 2.2.3 Complete Model Statistics

- **Total Parameters:** 6.4M
- **Trainable Parameters:** 4.2M (encoder frozen)
- **Model Size:** ~25MB saved checkpoint
- **Inference Time:** 2-5 seconds per image (CPU)

### 2.3 Training Configuration

**Optimization Strategy:**

- **Loss Function:** Cross-Entropy Loss
- **Optimizer:** Adam (β₁=0.9, β₂=0.999)
- **Learning Rate:** 0.001 (no scheduling)
- **Batch Size:** 32 images
- **Epochs:** 10 (2 epochs completed in practice)
- **Hardware:** Intel Core i5 CPU (no GPU)

**Training Procedure:**

1. Image features extracted via frozen MobileNetV2 encoder
2. Captions tokenized and padded to maximum length
3. Teacher forcing during training (ground truth fed to decoder)
4. Gradient clipping to prevent exploding gradients
5. Checkpoint saving after each epoch

**Data Augmentation:** None (to reduce training time)

---

## 3. IMPLEMENTATION DETAILS

### 3.1 Technology Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Deep Learning Framework | PyTorch | 2.9.1+cpu |
| Computer Vision | torchvision | Latest |
| Web Framework | Streamlit | Latest |
| Programming Language | Python | 3.11 |
| Image Processing | Pillow | Latest |
| Text Processing | NLTK | Latest |

### 3.2 Project Structure

```
Project/
├── data/                      # Dataset storage
│   ├── Flickr8k_Dataset/     # Images
│   └── Flickr8k_text/        # Captions
├── checkpoints/              # Trained models
│   ├── best_model.pth       # Best validation loss
│   └── latest_model.pth     # Latest checkpoint
├── preprocessed/            # Vocabulary & splits
│   ├── vocab.pkl           # Word mappings
│   ├── train_data.json     # Training pairs
│   └── test_data.json      # Test pairs
├── model.py                # Architecture definition
├── train.py               # Training loop
├── inference.py          # Caption generation
├── preprocess.py        # Data preprocessing
├── app.py              # Web application (home)
└── pages/              # Multi-page app
    ├── 1_📷_Caption_Generator.py
    ├── 2_ℹ️_About.py
    └── 3_🖼️_Demo_Gallery.py
```

### 3.3 Web Application Features

**VisionTalk** - A modern web interface with:

1. **Home Page:** Project overview, features, statistics, workflow
2. **Caption Generator:** Image upload, real-time caption generation, download functionality
3. **About Page:** Technical documentation, architecture details
4. **Demo Gallery:** Example outputs from test set

**UI Design Highlights:**
- Responsive grid layouts
- Purple gradient color scheme (#6366F1 → #8B5CF6)
- Inter font family for modern typography
- Large text sizes for accessibility (22-96px)
- Smooth hover animations and transitions
- Mobile-responsive design

---

## 4. RESULTS AND ANALYSIS

### 4.1 Training Performance

| Metric | Value |
|--------|-------|
| Epochs Completed | 2/10 |
| Training Time | ~2 hours (CPU) |
| Final Training Loss | ~3.5 (decreasing) |
| Average Epoch Time | ~60 minutes |
| Convergence | In progress |

**Note:** Limited training (2 epochs) due to time constraints. Full training (10 epochs) recommended for production quality.

### 4.2 Sample Outputs

**Example 1:**  
**Image:** Dog playing in park  
**Generated Caption:** "a dog is running through the grass"  
**Quality:** Good object detection, simple structure

**Example 2:**  
**Image:** Children on beach  
**Generated Caption:** "a group of children playing on the beach"  
**Quality:** Correctly identifies multiple subjects

**Example 3:**  
**Image:** Mountain landscape  
**Generated Caption:** "a view of the mountains"  
**Quality:** Basic scene understanding

### 4.3 Qualitative Analysis

**Strengths:**
- ✅ Correct object identification (people, animals, common objects)
- ✅ Basic scene understanding (indoor/outdoor, beach, park)
- ✅ Fast inference (~2-5 seconds per image)
- ✅ Grammatically simple but correct sentences

**Limitations:**
- ⚠️ Limited vocabulary (2,995 words)
- ⚠️ Generic descriptions (lacks specific details)
- ⚠️ No attention mechanism (cannot focus on regions)
- ⚠️ Short training (2 epochs insufficient for optimal performance)

### 4.4 Performance Metrics

**Computational Efficiency:**
- CPU-only operation successful
- No GPU requirement (accessible on laptop)
- Memory usage: ~2GB RAM during inference
- Model load time: <5 seconds

---

## 5. CHALLENGES AND SOLUTIONS

### 5.1 Technical Challenges

| Challenge | Solution |
|-----------|----------|
| PyTorch download timeout | Created separate CPU-only installer |
| MobileNetV2 shape mismatch | Added AdaptiveAvgPool2d for consistent dimensions |
| Training loss shape error | Adjusted output slicing to match targets |
| Limited computational resources | Used lightweight MobileNetV2, batch size 32 |
| UI visibility issues | Redesigned with high-contrast colors, large fonts |

### 5.2 Design Decisions

1. **MobileNetV2 over ResNet50:** 10x fewer parameters, suitable for CPU
2. **Greedy decoding over Beam Search:** Faster inference, simpler implementation
3. **Frozen encoder:** Reduced trainable parameters, leveraged pretrained features
4. **Streamlit over Flask:** Rapid prototyping, built-in components
5. **Flickr8k over MS-COCO:** Smaller dataset, manageable with limited time

---

## 6. FUTURE ENHANCEMENTS

### 6.1 Model Improvements

1. **Attention Mechanism:** Implement visual attention to focus on relevant image regions
2. **Beam Search:** Replace greedy decoding for better caption diversity
3. **Larger Dataset:** Train on MS-COCO (120K images) for richer vocabulary
4. **Fine-tuning:** Unfreeze encoder layers for end-to-end training
5. **Evaluation Metrics:** Compute BLEU, METEOR, CIDEr scores

### 6.2 Application Features

1. **Batch Processing:** Upload and caption multiple images
2. **Caption Editing:** Allow users to refine generated captions
3. **Export Options:** Download as JSON, CSV, or annotated images
4. **Multilingual Support:** Generate captions in multiple languages
5. **API Endpoint:** RESTful API for integration with other systems

---

## 7. CONCLUSION

This project successfully demonstrates the implementation of an automated image captioning system using modern deep learning techniques. Despite computational constraints (CPU-only, limited training time), the system achieves functional caption generation suitable for educational purposes.

**Key Achievements:**
- ✅ Complete end-to-end pipeline from data to deployment
- ✅ Lightweight architecture suitable for resource-constrained environments
- ✅ User-friendly web interface for practical demonstration
- ✅ Modular codebase for easy extension and experimentation

**Learning Outcomes:**
- Deep understanding of encoder-decoder architectures
- Practical experience with PyTorch and modern DL frameworks
- Web deployment skills using Streamlit
- Problem-solving in resource-constrained scenarios

The project provides a solid foundation for future enhancements and demonstrates the accessibility of deep learning technology when properly optimized.

---

## 8. REFERENCES

1. **Vinyals, O., et al.** (2015). *Show and Tell: A Neural Image Caption Generator.* CVPR 2015.

2. **Xu, K., et al.** (2015). *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention.* ICML 2015.

3. **Sandler, M., et al.** (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR 2018.

4. **Hochreiter, S., & Schmidhuber, J.** (1997). *Long Short-Term Memory.* Neural Computation, 9(8), 1735-1780.

5. **PyTorch Documentation** (2026). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* https://pytorch.org/docs/

6. **Flickr8k Dataset.** University of Illinois. https://github.com/jbrownlee/Datasets/releases/

7. **Streamlit Documentation** (2026). *The fastest way to build data apps.* https://docs.streamlit.io/

---

## APPENDIX A: Code Snippets

### Model Architecture (Simplified)

```python
class EncoderCNN(nn.Module):
    def __init__(self, embed_size=256):
        super().__init__()
        mobilenet = models.mobilenet_v2(weights='DEFAULT')
        self.features = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1280, embed_size)
        
    def forward(self, images):
        features = self.features(images)
        features = self.pool(features).squeeze()
        return self.fc(features)

class DecoderLSTM(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
        
    def forward(self, features, captions):
        embeddings = self.embedding(captions)
        embeddings = torch.cat((features.unsqueeze(1), embeddings), dim=1)
        lstm_out, _ = self.lstm(embeddings)
        return self.fc(lstm_out)
```

### Training Loop (Simplified)

```python
for epoch in range(num_epochs):
    for images, captions in dataloader:
        optimizer.zero_grad()
        outputs = model(images, captions[:, :-1])
        loss = criterion(outputs[:, 1:, :].reshape(-1, vocab_size),
                        captions[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
```

---

## APPENDIX B: Installation & Usage

### Setup Instructions

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install PyTorch (CPU)
python install_pytorch.py

# 3. Install dependencies
pip install pillow numpy matplotlib nltk tqdm streamlit

# 4. Download dataset
python download_data.py

# 5. Preprocess data
python preprocess.py

# 6. Train model
python train.py

# 7. Launch web app
streamlit run app.py
```

### Quick Test

```python
from inference import generate_caption
caption = generate_caption('path/to/image.jpg')
print(caption)
```

---

**END OF REPORT**

*This report was prepared as part of the Deep Learning course requirements. All code and documentation are available in the project repository.*
