"""
QUICK START GUIDE - Run this in 2 hours!
"""

print("""
╔══════════════════════════════════════════════════════════════╗
║          VisionTalk: Image Captioning System                 ║
║              2-Hour Quick Start Guide                        ║
╚══════════════════════════════════════════════════════════════╝

📋 TIMELINE (2 hours total):

┌─────────────────────────────────────────────────────────────┐
│ Step 1: Setup (10 minutes)                                   │
│ ─────────────────────────────────────────────────────────── │
│ 1. Open PowerShell in this folder                           │
│ 2. Run: pip install -r requirements.txt                      │
│ 3. Run: python test_setup.py                                 │
│                                                               │
│ ✓ Verify all tests pass before continuing                   │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ Step 2: Download Dataset (20 minutes)                        │
│ ─────────────────────────────────────────────────────────── │
│ Run: python download_data.py                                 │
│                                                               │
│ Downloads ~1GB Flickr8k dataset (8,091 images)              │
│ ⏱️  Time: 15-20 minutes (depends on internet speed)         │
│                                                               │
│ If download fails:                                           │
│ • Manual download links provided in script output            │
│ • Save to data/ folder and extract                           │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ Step 3: Preprocess (5 minutes)                               │
│ ─────────────────────────────────────────────────────────── │
│ Run: python preprocess.py                                    │
│                                                               │
│ • Cleans captions                                            │
│ • Builds vocabulary (~2,500 words)                           │
│ • Creates train/test split                                   │
│ • Saves to processed_data.pkl                                │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ Step 4: Train Model (60-90 minutes) ⏰ LONGEST STEP          │
│ ─────────────────────────────────────────────────────────── │
│ Run: python train.py                                         │
│                                                               │
│ 🎯 Quick Demo (30 min): Edit train.py, set num_epochs=5     │
│ 📊 Good Results (60 min): Default num_epochs=10              │
│ 🏆 Best Results (90 min): Set num_epochs=15                  │
│                                                               │
│ Progress indicators:                                         │
│ • Epoch 1-3: Loss ~4.0-3.5 (learning words)                 │
│ • Epoch 4-7: Loss ~3.0-2.5 (forming sentences)              │
│ • Epoch 8-10: Loss ~2.0-1.8 (coherent captions)             │
│                                                               │
│ 💡 Tip: You can use the model even during training!         │
│    Latest checkpoint saved after each epoch                  │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ Step 5: Generate Captions (5 minutes) 🎉                     │
│ ─────────────────────────────────────────────────────────── │
│ Run: python inference.py                                     │
│                                                               │
│ Options:                                                     │
│ 1. Test on dataset images                                   │
│ 2. Test on your own image                                   │
│                                                               │
│ Example output:                                              │
│ 🤖 "a dog is running through the grass"                     │
│ 🤖 "the sun is setting over the ocean"                      │
└─────────────────────────────────────────────────────────────┘

⚙️  OPTIMIZATION TIPS:

For FASTER training (if you're short on time):
─────────────────────────────────────────────────
Edit train.py:
  num_epochs=5        # Quick demo
  batch_size=16       # If out of memory

For BETTER results (if you have more time):
─────────────────────────────────────────────────
Edit train.py:
  num_epochs=15-20    # Better captions
  batch_size=32       # Default

🐛 TROUBLESHOOTING:

Problem: Out of memory
├─ Solution: Reduce batch_size to 16 or 8 in train.py

Problem: Training too slow
├─ Solution 1: Reduce num_epochs to 5
└─ Solution 2: Close other programs

Problem: Dataset download fails
└─ Solution: Manual download instructions in download_data.py

Problem: Poor captions
├─ Reason: Not trained enough
└─ Solution: Train for more epochs (15-20)

📊 EXPECTED RESULTS:

After 10 epochs of training:
├─ Training Loss: ~1.8-2.2
├─ Caption Quality: Good, mostly coherent
└─ Example: "a dog is playing in the park"

After 15-20 epochs:
├─ Training Loss: ~1.5-1.8
├─ Caption Quality: Very good, detailed
└─ Example: "a brown dog is running through the grass"

🎓 DELIVERABLES FOR YOUR PROJECT:

✓ Trained model (checkpoints/best_model.pth)
✓ Training logs (loss curve)
✓ Sample captions (save screenshots)
✓ Code documentation (README.md)
✓ Report (use template in README.md)

📁 PROJECT STRUCTURE:

Project/
├── model.py           ← CNN + LSTM architecture
├── train.py           ← Training loop
├── inference.py       ← Generate captions
├── preprocess.py      ← Data preparation
├── download_data.py   ← Dataset download
├── test_setup.py      ← Verify installation
├── requirements.txt   ← Dependencies
└── README.md          ← Full documentation

🚀 QUICK COMMANDS (copy-paste these):

# Step 1: Install
pip install -r requirements.txt
python test_setup.py

# Step 2-3: Prepare data
python download_data.py
python preprocess.py

# Step 4: Train (grab coffee ☕)
python train.py

# Step 5: Test
python inference.py

═══════════════════════════════════════════════════════════════

Ready to start? Run:
    python test_setup.py

Good luck! 🎓

═══════════════════════════════════════════════════════════════
""")
