# Multimodal Sentiment Analysis - Team Setup Guide

**Project:** Statistical Machine Learning Final Project  
**Team Members:** Mai Gaye, Jean Johnson, Jacob Lusenhop, Aarya Choudary, Benhar John
---
##  Table of Contents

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
# 2. Install ALL dependencies with ONE command
python -m pip install torch torchvision torchaudio
python -m pip install -r requirements.txt

# 3. Set up Kaggle API credentials
mkdir -p ~/.kaggle
# Download kaggle.json from https://www.kaggle.com/settings
cp /path/to/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# 4. Run data collection (EVERYONE MUST DO THIS FIRST)
cd notebooks
python load_data.py

**Expected time:** 5-15 minutes depending on internet speed

## 📁 Project Structure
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


## 🛠️ Setup Instructions

### System Requirements

- Python 3.8 or higher
- pip (Python package manager)
- ~10 GB free disk space for data
- Internet connection
- CUDA-capable GPU (recommended) or CPU

### Installation

#### One-Command Setup (Recommended)
python -m pip install -r requirements.txt


That's it! This installs everything you need: PyTorch, Transformers, Pandas, Kaggle, and all other dependencies.

**Time:** 5-10 minutes

---

#### Alternative Installation Methods

**If you get permission errors:**
python -m pip install -r requirements.txt --user

**On Linux/Mac with "externally managed" error:**
python -m pip install -r requirements.txt --break-system-packages

**Using Virtual Environment (Clean Setup):**
# Create virtual environment
python -m venv venv

# Activate it
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

**Using Conda:**
conda create -n sentiment python=3.10
conda activate sentiment
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt

**Minimal/Fast Installation:**
# If you want faster setup with just essentials
python -m pip install -r requirements-minimal.txt

---

#### Verify Installation

Test that everything installed correctly:

python -c "import torch; print('✓ PyTorch:', torch.__version__)"
python -c "import torch; print('✓ CUDA Available:', torch.cuda.is_available())"
python -c "import transformers; print('✓ Transformers')"
python -c "import pandas; print('✓ Pandas')"
python -c "import kagglehub; print('✓ Kagglehub')"

**Expected Output:**
✓ PyTorch: 2.x.x
✓ CUDA Available: True (or False if CPU-only)
✓ Transformers
✓ Pandas
✓ Kagglehub

##  Data Collection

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
============================================================
MULTIMODAL SENTIMENT ANALYSIS - DATA COLLECTION (FIXED)
============================================================

Starting dataset downloads...
Downloaded mvsa-single to /Users/maigaye1/.cache/kagglehub/datasets/vincemarcs/mvsasingle/versions/1
Downloaded mvsa-multiple to /Users/maigaye1/.cache/kagglehub/datasets/vincemarcs/mvsamultiple/versions/1
Downloaded twitter data to /Users/maigaye1/.cache/kagglehub/datasets/dunyajasim/twitter-dataset-for-sentiment-analysis/versions/1
  mvsa-single already exists, skipping copy...
  mvsa-multiple already exists, skipping copy...
  twitter-data already exists, skipping copy...
All datasets downloaded and organized!

============================================================


==================================================
Loading All Datasets
==================================================

Loading MVSA-Single dataset...
  Loaded 1000 samples from MVSA-Single
Loading MVSA-Multiple dataset...
  Loaded 1000 samples from MVSA-Multiple
Loading Twitter dataset...
  Excel columns: ['File Name', 'Caption', 'LABEL']
  Loaded 1000 samples from Twitter dataset

==================================================
Total samples loaded: 3000

Dataset distribution:
dataset
mvsa-single      1000
mvsa-multiple    1000
twitter          1000
Name: count, dtype: int64

Sentiment distribution:
sentiment_label
2    1182
1    1125
0     693
Name: count, dtype: int64
==================================================

Validating dataset...

Validation Results:
  Total samples: 3000
  Valid samples: 3000
  Missing images: 0
  Missing text: 0
  Corrupted images: 1

Processed data saved to: data/processed/combined_dataset.csv

============================================================
DATA COLLECTION COMPLETE!
============================================================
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

**Status:** Completed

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

---

## Testing & Validation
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

## Deliverables Checklist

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

##  Resources

### Papers
1. RegNet: "Designing Network Design Spaces" (CVPR 2020)
2. RoBERTa: "A Robustly Optimized BERT Pretraining Approach" (2019)
3. Attention: "Attention Is All You Need" (NeurIPS 2017)
4. Multimodal Fusion: See project references

### Datasets
- MVSA-Single: Kaggle dataset
- MVSA-Multiple: Kaggle dataset
- Twitter Sentiment: Kaggle dataset

##  Final Checklist Before Starting

- [ ] Installed all dependencies (`requirements.txt`)
- [ ] Set up Kaggle credentials
- [ ] Ran `load_data.py` successfully
- [ ] Verified data in `data/processed/`
- [ ] Tested imports work
- [ ] Read team responsibilities section
- [ ] Know who to contact for help
- [ ] Understood integration formats


