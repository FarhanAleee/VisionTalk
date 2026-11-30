"""
Training script for Image Captioning Model
Optimized for Core i5 laptops with limited resources
"""
import os
import pickle
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from model import ImageCaptioningModel

class Flickr8kDataset(Dataset):
    """Custom Dataset for Flickr8k"""
    def __init__(self, image_ids, captions_dict, word_to_idx, images_dir, max_length=40, transform=None):
        self.image_ids = image_ids
        self.captions_dict = captions_dict
        self.word_to_idx = word_to_idx
        self.images_dir = Path(images_dir)
        self.max_length = max_length
        self.transform = transform
        
        # Create (image, caption) pairs
        self.samples = []
        for img_id in image_ids:
            if img_id in captions_dict:
                for caption in captions_dict[img_id]:
                    self.samples.append((img_id, caption))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_id, caption = self.samples[idx]
        
        # Load image
        img_path = self.images_dir / img_id
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Convert caption to indices
        tokens = caption.split()
        caption_indices = [self.word_to_idx.get(token, self.word_to_idx['<UNK>']) for token in tokens]
        
        # Pad caption
        if len(caption_indices) < self.max_length:
            caption_indices += [self.word_to_idx['<PAD>']] * (self.max_length - len(caption_indices))
        else:
            caption_indices = caption_indices[:self.max_length]
        
        caption_tensor = torch.tensor(caption_indices, dtype=torch.long)
        
        return image, caption_tensor

def train_model(num_epochs=10, batch_size=32, learning_rate=0.001):
    """
    Main training function
    Optimized for laptop: small batch size, limited epochs
    """
    print("=" * 50)
    print("TRAINING IMAGE CAPTIONING MODEL")
    print("=" * 50)
    
    # Check for GPU (use if available, otherwise CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    
    # Load preprocessed data
    print("\n📁 Loading preprocessed data...")
    try:
        with open('processed_data.pkl', 'rb') as f:
            data = pickle.load(f)
    except FileNotFoundError:
        print("❌ processed_data.pkl not found!")
        print("   Please run 'python preprocess.py' first")
        return
    
    captions = data['captions']
    word_to_idx = data['word_to_idx']
    idx_to_word = data['idx_to_word']
    train_images = data['train_images']
    vocab_size = data['vocab_size']
    max_length = data['max_length']
    
    print(f"✓ Vocabulary size: {vocab_size}")
    print(f"✓ Training images: {len(train_images)}")
    
    # Image transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create dataset and dataloader
    print("\n📦 Creating dataset...")
    images_dir = Path("data/Flicker8k_Dataset")
    
    if not images_dir.exists():
        print(f"❌ Images directory not found: {images_dir}")
        return
    
    train_dataset = Flickr8kDataset(
        train_images, captions, word_to_idx, images_dir, max_length, transform
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0,  # 0 for Windows compatibility
        pin_memory=True if device.type == 'cuda' else False
    )
    
    print(f"✓ Training samples: {len(train_dataset)}")
    print(f"✓ Batches per epoch: {len(train_loader)}")
    
    # Create model
    print("\n🏗️  Building model...")
    model = ImageCaptioningModel(
        embed_size=256,
        hidden_size=512,
        vocab_size=vocab_size,
        num_layers=1
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Total parameters: {total_params:,}")
    print(f"✓ Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=word_to_idx['<PAD>'])
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Create checkpoint directory
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    
    # Training loop
    print("\n" + "=" * 50)
    print("TRAINING START")
    print("=" * 50)
    
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for images, captions in progress_bar:
            images = images.to(device)
            captions = captions.to(device)
            
            # Forward pass
            # Split captions into input and target
            captions_input = captions[:, :-1]
            captions_target = captions[:, 1:]
            
            outputs = model(images, captions_input)
            
            # Remove the first output (corresponds to image feature input)
            # outputs shape: (batch, seq_len+1, vocab_size)
            # We want: (batch, seq_len, vocab_size) to match target
            outputs = outputs[:, 1:, :]
            
            # Calculate loss
            loss = criterion(
                outputs.reshape(-1, vocab_size),
                captions_target.reshape(-1)
            )
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Calculate average loss
        avg_loss = epoch_loss / len(train_loader)
        
        print(f'\nEpoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}')
        
        # Save checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'vocab_size': vocab_size,
                'word_to_idx': word_to_idx,
                'idx_to_word': idx_to_word,
                'max_length': max_length
            }
            
            checkpoint_path = checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, checkpoint_path)
            print(f'✓ Saved best model (loss: {avg_loss:.4f})')
        
        # Save latest checkpoint
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'vocab_size': vocab_size,
            'word_to_idx': word_to_idx,
            'idx_to_word': idx_to_word,
            'max_length': max_length
        }
        
        checkpoint_path = checkpoint_dir / 'latest_model.pth'
        torch.save(checkpoint, checkpoint_path)
    
    print("\n" + "=" * 50)
    print("✅ TRAINING COMPLETE!")
    print("=" * 50)
    print(f"Best loss: {best_loss:.4f}")
    print(f"Model saved to: {checkpoint_dir / 'best_model.pth'}")
    print("\nNext step: Run 'python inference.py' to generate captions!")
    print("=" * 50)

if __name__ == "__main__":
    # Training configuration for laptop
    # Adjust these based on your laptop's capability
    train_model(
        num_epochs=10,      # Quick training (increase to 15-20 for better results)
        batch_size=32,      # Small batch size for limited RAM
        learning_rate=0.001
    )
