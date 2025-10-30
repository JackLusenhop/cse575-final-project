# Multimodal Sentiment Analysis - Team Setup Guide

**Project:** Statistical Machine Learning Final Project  
**Team Members:** Mai Gaye, Jean Johnson, Jacob Lusenhop, Aarya Choudary, Benhar John

---

## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [Project Structure](#project-structure)
3. [Setup Instructions](#setup-instructions)
4. [Data Collection](#data-collection)
5. [Team Responsibilities](#team-responsibilities)
6. [Integration Guide](#integration-guide)
7. [Testing & Validation](#testing--validation)
8. [Common Issues](#common-issues)
9. [Project Timeline](#project-timeline)

---

## 🚀 Quick Start

### For Everyone (First Time Setup)

```bash
# 1. Clone the repository
git clone <repository-url>
cd cse575-final-project

# 2. Install ALL dependencies with ONE command
python -m pip install -r requirements.txt

# 3. Set up Kaggle API credentials
mkdir -p ~/.kaggle
# Download kaggle.json from https://www.kaggle.com/settings
cp /path/to/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# 4. Run data collection (EVERYONE MUST DO THIS FIRST)
cd notebooks
python load_data.py
```

**Expected time:** 15-45 minutes depending on internet speed

---

## 📁 Project Structure

```
cse575-final-project/
├── data/
│   ├── raw/                          # Downloaded datasets (DO NOT COMMIT)
│   │   ├── mvsa-single/
│   │   ├── mvsa-multiple/
│   │   └── twitter-data/
│   ├── processed/                    # Cleaned data
│   │   └── combined_dataset.csv      # Main dataset file
│   └── features/                     # Extracted features
│       ├── visual_features.npy       # Visual features [N, 512]
│       ├── text_features.npy         # Text features [N, 768]
│       └── metadata.csv              # Feature metadata
├── notebooks/
│   ├── load_data.py                  # Data collection script ✓
│   └── [your analysis notebooks]
├── src/
│   ├── dataset.py                    # PyTorch Dataset class ✓
│   ├── utils.py                      # Shared utilities ✓
│   ├── train.py                      # Training script
│   ├── evaluate.py                   # Evaluation script
│   └── models/
│       ├── visual_model.py           # Visual feature extraction ✓
│       ├── text_model.py             # Text feature extraction (TODO)
│       ├── attention_fusion_model.py # Attention-based fusion ✓
│       └── weighted_fusion_model.py  # Weighted fusion (TODO)
├── scripts/
│   ├── run_training.py               # Execute training
│   └── run_evaluation.py             # Execute evaluation
├── saved_models/                     # Model checkpoints (DO NOT COMMIT)
├── docs/                             # Documentation
├── requirements.txt                  # All dependencies ✓
├── requirements-minimal.txt          # Minimal installation ✓
├── .gitignore
└── README.md                         # This file
```

**Legend:** ✓ = Already implemented by Mai

---

## 🛠️ Setup Instructions

### System Requirements

- Python 3.8 or higher
- pip (Python package manager)
- ~10 GB free disk space for data
- Internet connection
- CUDA-capable GPU (recommended) or CPU

### Installation

#### One-Command Setup (Recommended)

```bash
python -m pip install -r requirements.txt
```

That's it! This installs everything you need: PyTorch, Transformers, Pandas, Kaggle, and all other dependencies.

**Time:** 5-10 minutes

---

#### Alternative Installation Methods

**If you get permission errors:**
```bash
python -m pip install -r requirements.txt --user
```

**On Linux/Mac with "externally managed" error:**
```bash
python -m pip install -r requirements.txt --break-system-packages
```

**Using Virtual Environment (Clean Setup):**
```bash
# Create virtual environment
python -m venv venv

# Activate it
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

**Using Conda:**
```bash
conda create -n sentiment python=3.10
conda activate sentiment
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
```

**Minimal/Fast Installation:**
```bash
# If you want faster setup with just essentials
python -m pip install -r requirements-minimal.txt
```

---

#### GPU Support (Optional)

If you have NVIDIA GPU and want to use CUDA:

**For CUDA 11.8:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

**For CUDA 12.1:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

**For CPU only:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

#### Verify Installation

Test that everything installed correctly:

```bash
python -c "import torch; print('✓ PyTorch:', torch.__version__)"
python -c "import torch; print('✓ CUDA Available:', torch.cuda.is_available())"
python -c "import transformers; print('✓ Transformers')"
python -c "import pandas; print('✓ Pandas')"
python -c "import kagglehub; print('✓ Kagglehub')"
```

**Expected Output:**
```
✓ PyTorch: 2.x.x
✓ CUDA Available: True (or False if CPU-only)
✓ Transformers
✓ Pandas
✓ Kagglehub
```

If all checks pass, you're ready! 🎉

For detailed installation troubleshooting, see `INSTALLATION.md`

---

## 📊 Data Collection

### Step 1: Configure Kaggle API

The project uses three datasets from Kaggle:
- MVSA-Single
- MVSA-Multiple  
- Twitter Sentiment Dataset

**Setup Kaggle credentials:**

1. Go to https://www.kaggle.com/settings
2. Scroll to "API" section
3. Click "Create New API Token"
4. Download `kaggle.json`
5. Place it in the correct location:

```bash
# Linux/Mac
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Windows
mkdir %USERPROFILE%\.kaggle
move Downloads\kaggle.json %USERPROFILE%\.kaggle\
```

### Step 2: Run Data Collection

```bash
cd notebooks
python load_data.py
```

**What this does:**
- Downloads MVSA-Single, MVSA-Multiple, and Twitter datasets
- Organizes them in `data/raw/`
- Creates combined dataset in `data/processed/combined_dataset.csv`
- Validates all samples
- Prints statistics

**Expected output:**
```
MULTIMODAL SENTIMENT ANALYSIS - DATA COLLECTION
================================================================

Starting dataset downloads...
Downloaded mvsa-single to /path/...
Downloaded mvsa-multiple to /path/...
Downloaded twitter data to /path/...

Loading All Datasets
==================================================
Loading MVSA-Single dataset...
  Loaded 1517 samples from MVSA-Single
Loading MVSA-Multiple dataset...
  Loaded 5129 samples from MVSA-Multiple
Loading Twitter dataset...
  Loaded X samples from Twitter dataset

Total samples loaded: Y
Dataset distribution:
mvsa-single      1517
mvsa-multiple    5129
twitter          X
Name: dataset, dtype: int64

Sentiment distribution:
0    negative
1    neutral
2    positive
Name: sentiment_label, dtype: int64

Validation Results:
  Total samples: Y
  Valid samples: Z
  Missing images: A
  Missing text: B

Processed data saved to: data/processed/combined_dataset.csv

DATA COLLECTION COMPLETE!
================================================================
```

### Step 3: Verify Data

```bash
# Check data structure
ls data/raw/
ls data/processed/

# Check CSV
head data/processed/combined_dataset.csv
```

---

## 👥 Team Responsibilities

### Mai Gaye - Data Collection, Visual Feature Extraction, Attention-Based Fusion

**Status:** ✅ Completed

**Files Implemented:**
- `notebooks/load_data.py` - Enhanced data collection
- `src/models/visual_model.py` - RegNet feature extractor
- `src/models/attention_fusion_model.py` - Attention fusion
- `src/dataset.py` - PyTorch Dataset class
- `src/utils.py` - Preprocessing utilities

**Outputs:**
- `data/processed/combined_dataset.csv` - Combined dataset
- `data/features/visual_features.npy` - Visual features [N, 512]

**Usage Example:**
```python
from src.models.visual_model import VisualFeatureExtractor
from src.models.attention_fusion_model import AttentionFusionModel

# Extract visual features
visual_extractor = VisualFeatureExtractor(feature_dim=512)
visual_features = visual_extractor.extract_features_from_path('image.jpg')

# Use attention fusion
fusion_model = AttentionFusionModel(
    text_dim=768,
    visual_dim=512,
    num_classes=3
)
predictions = fusion_model(text_features, visual_features)
```

---

### Jean Johnson & Jacob Lusenhop - Image Preprocessing, Visual Feature Extraction, Attention-Based Fusion

**Status:** 🔄 Coordinate with Mai

**Your Tasks:**
1. Review Mai's visual feature extraction implementation
2. Help test and validate visual features
3. Collaborate on attention-based fusion refinements
4. Create visualizations for attention weights

**Key Files to Work With:**
- `src/models/visual_model.py` - Review and test
- `src/models/attention_fusion_model.py` - Enhance if needed
- `src/utils.py` - Use for image preprocessing

**Getting Started:**
```bash
# Test visual model
cd src/models
python visual_model.py

# Test attention fusion
python attention_fusion_model.py

# If tests pass, you're ready to collaborate!
```

**Suggested Workflow:**
1. Extract visual features for full dataset
2. Analyze feature distributions
3. Tune attention mechanism hyperparameters
4. Create attention weight visualizations

---

### Aarya Choudary & Benhar John - Text Preprocessing, Text Feature Extraction, Weighted Fusion

**Status:** ⏳ TODO

**Your Tasks:**
1. Implement text preprocessing pipeline
2. Implement RoBERTa feature extraction
3. Implement weighted fusion model
4. Compare with attention-based fusion

**Files You Need to Create:**

#### 1. `src/preprocessing/text_preprocessing.py`
#### 2. `src/models/text_model.py`
#### 3. `src/models/weighted_fusion_model.py`

(See full README for code templates)

---

## 🧪 Testing & Validation

### Test Individual Components

```bash
# Test visual model (Mai's work)
cd src/models
python visual_model.py
# Expected: "Visual model test completed successfully!"

# Test attention fusion (Mai's work)
python attention_fusion_model.py
# Expected: "Attention fusion model test completed successfully!"

# Test dataset
cd ..
python dataset.py
# Expected: "Dataset test completed!"
```

### Validate Installation

```python
import pandas as pd
import numpy as np
from pathlib import Path

# Check data exists
assert Path('data/processed/combined_dataset.csv').exists()
df = pd.read_csv('data/processed/combined_dataset.csv')
print(f"✓ Dataset loaded: {len(df)} samples")

# Check required columns
required_cols = ['image_path', 'text', 'sentiment_label']
assert all(col in df.columns for col in required_cols)
print(f"✓ All required columns present")
```

---

## ⚠️ Common Issues

### Issue 1: Installation Fails

**Error:** Permission denied or pip errors

**Solutions:**
```bash
# Try with --user flag
python -m pip install -r requirements.txt --user

# Or use virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### Issue 2: Kaggle Download Fails

**Error:** `OSError: Could not find kaggle.json`

**Solution:**
```bash
# Check if file exists
ls -la ~/.kaggle/kaggle.json

# If not, download from Kaggle and place it
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### Issue 3: CUDA Out of Memory

**Error:** `RuntimeError: CUDA out of memory`

**Solutions:**
```python
# Option 1: Reduce batch size
batch_size = 16  # or even 8

# Option 2: Use CPU
device = 'cpu'

# Option 3: Clear cache
import torch
torch.cuda.empty_cache()
```

### Issue 4: Import Errors

**Error:** `ModuleNotFoundError: No module named 'src'`

**Solution:**
```bash
# Make sure you're in project root
cd cse575-final-project

# Add src to Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

---

## 📝 Deliverables Checklist

### Code
- [x] Data collection script
- [x] Visual feature extraction
- [x] Attention-based fusion
- [x] Shared utilities
- [x] Requirements files
- [ ] Text feature extraction
- [ ] Weighted fusion
- [ ] Training scripts
- [ ] Evaluation scripts

### Data
- [x] Combined dataset CSV
- [x] Visual features
- [ ] Text features
- [ ] Trained models
- [ ] Results CSV

### Documentation
- [x] README (this file)
- [x] Installation guide
- [ ] Code documentation
- [ ] API documentation

### Reports
- [ ] Progress report
- [ ] Final presentation slides
- [ ] Final project report

---

## 📚 Resources

### Documentation
- PyTorch: https://pytorch.org/docs/
- Transformers: https://huggingface.co/docs/transformers/
- Torchvision: https://pytorch.org/vision/stable/
- Pandas: https://pandas.pydata.org/docs/

### Papers
1. RegNet: "Designing Network Design Spaces" (CVPR 2020)
2. RoBERTa: "A Robustly Optimized BERT Pretraining Approach" (2019)
3. Attention: "Attention Is All You Need" (NeurIPS 2017)
4. Multimodal Fusion: See project references

### Datasets
- MVSA-Single: Kaggle dataset
- MVSA-Multiple: Kaggle dataset
- Twitter Sentiment: Kaggle dataset

---

## 💬 Need Help?

### Quick Checks
1. Read this README thoroughly
2. Check `INSTALLATION.md` for detailed setup
3. Run test functions in each file
4. Review error messages

### Contact Team Members
- **Data/Visual Issues:** Contact Mai
- **Text Issues:** Contact Aarya or Benhar
- **Fusion Issues:** Contact Jean or Jacob
- **General Issues:** Ask in team chat

---

## ✅ Final Checklist Before Starting

- [ ] Installed all dependencies (`requirements.txt`)
- [ ] Set up Kaggle credentials
- [ ] Ran `load_data.py` successfully
- [ ] Verified data in `data/processed/`
- [ ] Tested imports work
- [ ] Read team responsibilities section
- [ ] Know who to contact for help
- [ ] Understood integration formats

---

## 🎉 You're Ready!

Everything you need is set up. Start with your assigned tasks and coordinate with your teammates for integration.

**Remember:**
- Use `python -m pip install -r requirements.txt` for easy setup
- Test your code frequently
- Commit often with clear messages
- Ask for help when needed
- Document your work
- Have fun! 🚀

---

**Last Updated:** October 29, 2025  
**Maintained By:** Mai Gaye  
**Version:** 2.0 (Updated with requirements.txt)
