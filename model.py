"""
Image Captioning Model Architecture
- Encoder: MobileNetV2 (lightweight CNN)
- Decoder: LSTM (simpler than Transformer)
"""
import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    """
    CNN Encoder using pretrained MobileNetV2
    Extracts visual features from images
    """
    def __init__(self, embed_size=256):
        super(EncoderCNN, self).__init__()
        
        # Use MobileNetV2 - lightweight and fast
        mobilenet = models.mobilenet_v2(weights='DEFAULT')
        
        # Extract only the feature extractor (not classifier)
        self.mobilenet = mobilenet.features
        
        # Add adaptive pooling to get fixed size output
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Freeze CNN parameters (faster training)
        for param in self.mobilenet.parameters():
            param.requires_grad = False
        
        # Linear layer to project features to embedding size
        self.linear = nn.Linear(1280, embed_size)  # MobileNetV2 outputs 1280 features
        self.bn = nn.BatchNorm1d(embed_size)
        
    def forward(self, images):
        """
        Extract features from images
        Args:
            images: batch of images (batch_size, 3, 224, 224)
        Returns:
            features: (batch_size, embed_size)
        """
        with torch.no_grad():
            features = self.mobilenet(images)  # (batch, 1280, 7, 7)
            features = self.pool(features)      # (batch, 1280, 1, 1)
        
        # Flatten
        features = features.view(features.size(0), -1)  # (batch, 1280)
        
        # Project to embedding space
        features = self.linear(features)
        features = self.bn(features)
        
        return features

class DecoderLSTM(nn.Module):
    """
    LSTM Decoder for caption generation
    """
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super(DecoderLSTM, self).__init__()
        
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        
        # Word embedding layer
        self.embed = nn.Embedding(vocab_size, embed_size)
        
        # LSTM layer
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        
        # Linear layer to generate vocabulary distribution
        self.linear = nn.Linear(hidden_size, vocab_size)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, features, captions):
        """
        Generate captions from image features
        Args:
            features: image features from encoder (batch_size, embed_size)
            captions: caption tokens (batch_size, caption_length)
        Returns:
            outputs: predicted word distributions (batch_size, caption_length, vocab_size)
        """
        # Embed captions
        embeddings = self.embed(captions)
        
        # Concatenate image features with caption embeddings
        # Image features serve as the first "word"
        features = features.unsqueeze(1)  # (batch_size, 1, embed_size)
        embeddings = torch.cat((features, embeddings), dim=1)
        
        # Pass through LSTM
        hiddens, _ = self.lstm(embeddings)
        
        # Generate predictions
        outputs = self.linear(self.dropout(hiddens))
        
        return outputs
    
    def generate_caption(self, features, word_to_idx, idx_to_word, max_length=20):
        """
        Generate caption using greedy search
        Args:
            features: image features (1, embed_size)
            word_to_idx: word to index mapping
            idx_to_word: index to word mapping
            max_length: maximum caption length
        Returns:
            caption: generated caption as string
        """
        result = []
        states = None
        
        # Start with image features
        inputs = features.unsqueeze(1)
        
        for _ in range(max_length):
            # Forward pass through LSTM
            hiddens, states = self.lstm(inputs, states)
            outputs = self.linear(hiddens.squeeze(1))
            
            # Get predicted word
            predicted = outputs.argmax(1)
            predicted_idx = predicted.item()
            
            # Convert to word
            word = idx_to_word.get(predicted_idx, '<UNK>')
            
            # Stop if end token
            if word == 'endseq':
                break
            
            result.append(word)
            
            # Prepare next input
            inputs = self.embed(predicted).unsqueeze(1)
        
        # Remove 'startseq' if present and join
        caption = ' '.join([w for w in result if w not in ['startseq', '<PAD>', '<UNK>']])
        return caption

class ImageCaptioningModel(nn.Module):
    """
    Complete Image Captioning Model
    Combines Encoder and Decoder
    """
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super(ImageCaptioningModel, self).__init__()
        
        self.encoder = EncoderCNN(embed_size)
        self.decoder = DecoderLSTM(embed_size, hidden_size, vocab_size, num_layers)
        
    def forward(self, images, captions):
        """Forward pass for training"""
        features = self.encoder(images)
        outputs = self.decoder(features, captions)
        return outputs
    
    def generate_caption(self, image, word_to_idx, idx_to_word, max_length=20):
        """Generate caption for a single image"""
        features = self.encoder(image)
        caption = self.decoder.generate_caption(features, word_to_idx, idx_to_word, max_length)
        return caption

if __name__ == "__main__":
    # Test model
    print("Testing model architecture...")
    
    model = ImageCaptioningModel(embed_size=256, hidden_size=512, vocab_size=5000)
    
    # Dummy input
    images = torch.randn(4, 3, 224, 224)
    captions = torch.randint(0, 5000, (4, 20))
    
    outputs = model(images, captions)
    print(f"✓ Model output shape: {outputs.shape}")
    print(f"  Expected: (batch_size=4, caption_length=21, vocab_size=5000)")
    print("\n✅ Model architecture is working!")
