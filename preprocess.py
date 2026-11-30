"""
Preprocess Flickr8k dataset for training
- Load captions
- Clean and tokenize text
- Create vocabulary
- Prepare train/val split
"""
import os
import pickle
import string
from pathlib import Path
from collections import Counter
import numpy as np

def load_captions(filepath):
    """Load image captions from Flickr8k.token.txt"""
    print("📄 Loading captions...")
    captions = {}
    
    with open(filepath, 'r') as f:
        for line in f:
            # Format: image_name.jpg#0\tcaption
            parts = line.strip().split('\t')
            if len(parts) != 2:
                continue
            
            image_id = parts[0].split('#')[0]
            caption = parts[1]
            
            if image_id not in captions:
                captions[image_id] = []
            captions[image_id].append(caption)
    
    print(f"✓ Loaded captions for {len(captions)} images")
    return captions

def clean_caption(caption):
    """Clean and normalize caption text"""
    # Lowercase
    caption = caption.lower()
    # Remove punctuation
    caption = caption.translate(str.maketrans('', '', string.punctuation))
    # Remove extra spaces
    caption = ' '.join(caption.split())
    # Add start and end tokens
    caption = 'startseq ' + caption + ' endseq'
    return caption

def create_vocabulary(captions, min_freq=5):
    """Create vocabulary from captions"""
    print("\n📚 Creating vocabulary...")
    
    # Count word frequencies
    word_counts = Counter()
    for img_captions in captions.values():
        for caption in img_captions:
            caption = clean_caption(caption)
            word_counts.update(caption.split())
    
    # Keep words with frequency >= min_freq
    vocab = [word for word, count in word_counts.items() if count >= min_freq]
    vocab = sorted(vocab)
    
    # Create word to index mapping
    word_to_idx = {word: idx + 1 for idx, word in enumerate(vocab)}
    word_to_idx['<PAD>'] = 0  # Padding token
    word_to_idx['<UNK>'] = len(word_to_idx)  # Unknown token
    
    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    
    print(f"✓ Vocabulary size: {len(word_to_idx)}")
    print(f"  Most common words: {vocab[:10]}")
    
    return word_to_idx, idx_to_word

def preprocess_dataset():
    """Main preprocessing function"""
    print("=" * 50)
    print("PREPROCESSING FLICKR8K DATASET")
    print("=" * 50)
    
    data_dir = Path("data")
    
    # Load captions
    captions_file = data_dir / "Flickr8k.token.txt"
    if not captions_file.exists():
        print(f"❌ Captions file not found: {captions_file}")
        print("   Please run 'python download_data.py' first")
        return
    
    captions = load_captions(captions_file)
    
    # Clean all captions
    print("\n🧹 Cleaning captions...")
    for img_id in captions:
        captions[img_id] = [clean_caption(cap) for cap in captions[img_id]]
    print("✓ Captions cleaned")
    
    # Create vocabulary
    word_to_idx, idx_to_word = create_vocabulary(captions, min_freq=5)
    
    # Load train/test splits
    train_file = data_dir / "Flickr_8k.trainImages.txt"
    test_file = data_dir / "Flickr_8k.testImages.txt"
    
    train_images = set()
    test_images = set()
    
    if train_file.exists():
        with open(train_file, 'r') as f:
            train_images = set(line.strip() for line in f)
        print(f"\n✓ Training images: {len(train_images)}")
    
    if test_file.exists():
        with open(test_file, 'r') as f:
            test_images = set(line.strip() for line in f)
        print(f"✓ Test images: {len(test_images)}")
    
    # If split files don't exist, create random split
    if not train_images and not test_images:
        print("\n⚠️  Split files not found. Creating 80-20 split...")
        all_images = list(captions.keys())
        np.random.shuffle(all_images)
        split_idx = int(0.8 * len(all_images))
        train_images = set(all_images[:split_idx])
        test_images = set(all_images[split_idx:])
        print(f"✓ Training images: {len(train_images)}")
        print(f"✓ Test images: {len(test_images)}")
    
    # Save processed data
    print("\n💾 Saving processed data...")
    
    processed_data = {
        'captions': captions,
        'word_to_idx': word_to_idx,
        'idx_to_word': idx_to_word,
        'train_images': list(train_images),
        'test_images': list(test_images),
        'vocab_size': len(word_to_idx),
        'max_length': 40  # Maximum caption length
    }
    
    with open('processed_data.pkl', 'wb') as f:
        pickle.dump(processed_data, f)
    
    print("✓ Saved to processed_data.pkl")
    
    # Print statistics
    print("\n" + "=" * 50)
    print("DATASET STATISTICS")
    print("=" * 50)
    print(f"Total images: {len(captions)}")
    print(f"Training images: {len(train_images)}")
    print(f"Test images: {len(test_images)}")
    print(f"Vocabulary size: {len(word_to_idx)}")
    print(f"Max caption length: {processed_data['max_length']}")
    print("=" * 50)
    print("\n✅ Preprocessing complete!")
    print("Next step: Run 'python train.py'")
    print("=" * 50)

if __name__ == "__main__":
    preprocess_dataset()
