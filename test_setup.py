"""
Quick test script to verify everything is set up correctly
Run this before starting the main workflow
"""

def test_imports():
    """Test if all required packages are installed"""
    print("=" * 50)
    print("TESTING INSTALLATION")
    print("=" * 50)
    
    packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'PIL': 'Pillow',
        'numpy': 'NumPy',
        'matplotlib': 'Matplotlib',
        'nltk': 'NLTK',
        'tqdm': 'tqdm'
    }
    
    failed = []
    
    for module, name in packages.items():
        try:
            __import__(module)
            print(f"✓ {name} installed")
        except ImportError:
            print(f"❌ {name} NOT installed")
            failed.append(name)
    
    if failed:
        print("\n⚠️  Missing packages:")
        print("   Run: pip install -r requirements.txt")
        return False
    
    print("\n✅ All packages installed!")
    return True

def test_pytorch():
    """Test PyTorch installation"""
    print("\n" + "=" * 50)
    print("TESTING PYTORCH")
    print("=" * 50)
    
    try:
        import torch
        print(f"✓ PyTorch version: {torch.__version__}")
        print(f"✓ CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"✓ CUDA version: {torch.version.cuda}")
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
            print("\n🚀 GPU training available! (5x faster)")
        else:
            print("\n💻 CPU training only (slower but works fine)")
        
        return True
    except Exception as e:
        print(f"❌ PyTorch test failed: {e}")
        return False

def test_model():
    """Test model architecture"""
    print("\n" + "=" * 50)
    print("TESTING MODEL ARCHITECTURE")
    print("=" * 50)
    
    try:
        from model import ImageCaptioningModel
        import torch
        
        # Create dummy model
        model = ImageCaptioningModel(
            embed_size=256,
            hidden_size=512,
            vocab_size=5000,
            num_layers=1
        )
        
        # Test forward pass
        dummy_images = torch.randn(2, 3, 224, 224)
        dummy_captions = torch.randint(0, 5000, (2, 20))
        
        outputs = model(dummy_images, dummy_captions)
        
        print(f"✓ Model created successfully")
        print(f"✓ Input shape: {dummy_images.shape}")
        print(f"✓ Output shape: {outputs.shape}")
        print(f"✓ Expected: (2, 21, 5000)")
        
        return True
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False

def print_next_steps():
    """Print next steps"""
    print("\n" + "=" * 50)
    print("NEXT STEPS")
    print("=" * 50)
    print("\n1. Download dataset:")
    print("   python download_data.py")
    print("\n2. Preprocess data:")
    print("   python preprocess.py")
    print("\n3. Train model:")
    print("   python train.py")
    print("\n4. Generate captions:")
    print("   python inference.py")
    print("\n" + "=" * 50)

if __name__ == "__main__":
    success = True
    
    success = test_imports() and success
    success = test_pytorch() and success
    success = test_model() and success
    
    if success:
        print("\n" + "=" * 50)
        print("✅ ALL TESTS PASSED!")
        print("=" * 50)
        print_next_steps()
    else:
        print("\n" + "=" * 50)
        print("❌ SOME TESTS FAILED")
        print("=" * 50)
        print("\nPlease fix the issues before proceeding.")
        print("If you need help, check README.md")
