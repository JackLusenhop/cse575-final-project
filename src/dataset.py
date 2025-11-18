"""
PyTorch Dataset class for multimodal sentiment analysis
Handles loading and preprocessing of image-text pairs
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class MultimodalSentimentDataset(Dataset):
    """
    Dataset for multimodal sentiment analysis
    Loads image-text pairs with sentiment labels
    """
    
    def __init__(self,
                 dataframe: pd.DataFrame,
                 image_transform=None,
                 max_text_length: int = 128,
                 filter_missing: bool = True):
        """
        Args:
            dataframe: DataFrame with columns [image_path, text, sentiment_label]
            image_transform: Torchvision transforms for images
            max_text_length: Maximum length for text
            filter_missing: Whether to filter out samples with missing data
        """
        self.df = dataframe.copy()
        self.image_transform = image_transform
        self.max_text_length = max_text_length
        
        # Filter out samples with missing data if requested
        if filter_missing:
            self.df = self._filter_valid_samples()
        
        # Reset index
        self.df = self.df.reset_index(drop=True)
        
        print(f"Dataset initialized with {len(self.df)} samples")
    
    def _filter_valid_samples(self):
        """Filter out samples with missing images or text"""
        valid_mask = pd.notna(self.df['image_path']) & \
                     pd.notna(self.df['text']) & \
                     (self.df['text'] != '') & \
                     (self.df['image_path'] != '')
        
        # Check if image files exist
        exists_mask = self.df['image_path'].apply(
            lambda x: Path(x).exists() if pd.notna(x) else False
        )
        
        final_mask = valid_mask & exists_mask
        
        filtered_df = self.df[final_mask]
        
        print(f"Filtered from {len(self.df)} to {len(filtered_df)} valid samples")
        return filtered_df
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx) -> Dict:
        """
        Get a sample from the dataset
        
        Returns:
            Dict with keys: 'image', 'text', 'label', 'image_path'
        """
        row = self.df.iloc[idx]
        
        # Load image
        try:
            image = Image.open(row['image_path']).convert('RGB')
            if self.image_transform:
                image = self.image_transform(image)
        except Exception as e:
            print(f"Error loading image {row['image_path']}: {e}")
            # Return a blank image if loading fails
            image = torch.zeros(3, 224, 224)
        
        # Get text
        text = str(row['text'])[:self.max_text_length]
        
        # Get label
        label = int(row['sentiment_label'])
        
        sample = {
            'image': image,
            'text': text,
            'label': label,
            'image_path': row['image_path']
        }
        
        return sample
    
    def get_label_distribution(self):
        """Get distribution of labels in the dataset"""
        return self.df['sentiment_label'].value_counts().to_dict()
    
    def get_dataset_info(self):
        """Get dataset statistics"""
        info = {
            'total_samples': len(self.df),
            'label_distribution': self.get_label_distribution(),
            'datasets': self.df['dataset'].value_counts().to_dict() if 'dataset' in self.df.columns else {},
            'avg_text_length': self.df['text'].str.len().mean(),
            'max_text_length': self.df['text'].str.len().max(),
            'min_text_length': self.df['text'].str.len().min()
        }
        return info


class MultimodalDataModule:
    """
    Data module to handle train/val/test splits and dataloaders
    """
    
    def __init__(self,
                 dataframe: pd.DataFrame,
                 image_transform,
                 batch_size: int = 32,
                 train_split: float = 0.7,
                 val_split: float = 0.15,
                 test_split: float = 0.15,
                 random_seed: int = 42,
                 num_workers: int = 4):
        """
        Args:
            dataframe: Complete dataset DataFrame
            image_transform: Image transformation pipeline
            batch_size: Batch size for dataloaders
            train_split: Proportion of data for training
            val_split: Proportion of data for validation
            test_split: Proportion of data for testing
            random_seed: Random seed for reproducibility
            num_workers: Number of workers for dataloaders
        """
        self.df = dataframe
        self.image_transform = image_transform
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.random_seed = random_seed
        
        # Validate splits
        assert abs(train_split + val_split + test_split - 1.0) < 1e-6, \
            "Splits must sum to 1.0"
        
        # Split data
        self.train_df, self.val_df, self.test_df = self._split_data(
            train_split, val_split, test_split
        )
        
        # Create datasets
        self.train_dataset = MultimodalSentimentDataset(
            self.train_df, image_transform
        )
        self.val_dataset = MultimodalSentimentDataset(
            self.val_df, image_transform
        )
        self.test_dataset = MultimodalSentimentDataset(
            self.test_df, image_transform
        )
    
    def _split_data(self, train_split, val_split, test_split):
        """Split data into train/val/test"""
        # Shuffle
        df_shuffled = self.df.sample(frac=1, random_state=self.random_seed).reset_index(drop=True)
        
        n = len(df_shuffled)
        train_end = int(n * train_split)
        val_end = train_end + int(n * val_split)
        
        train_df = df_shuffled[:train_end]
        val_df = df_shuffled[train_end:val_end]
        test_df = df_shuffled[val_end:]
        
        print(f"\nData split:")
        print(f"  Train: {len(train_df)} samples ({train_split*100:.1f}%)")
        print(f"  Val:   {len(val_df)} samples ({val_split*100:.1f}%)")
        print(f"  Test:  {len(test_df)} samples ({test_split*100:.1f}%)")
        
        return train_df, val_df, test_df
    
    def train_dataloader(self):
        """Get training dataloader"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def val_dataloader(self):
        """Get validation dataloader"""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def test_dataloader(self):
        """Get test dataloader"""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def get_all_dataloaders(self):
        """Get all dataloaders"""
        return {
            'train': self.train_dataloader(),
            'val': self.val_dataloader(),
            'test': self.test_dataloader()
        }
    
    def get_dataset_info(self):
        """Get information about all datasets"""
        return {
            'train': self.train_dataset.get_dataset_info(),
            'val': self.val_dataset.get_dataset_info(),
            'test': self.test_dataset.get_dataset_info()
        }

class TextualDataset(Dataset):
    """
    Text-only dataset with text-label
    """

    def __init__(self, dataframe, tokenizer):
        """
        Args:
            base_dir (string): Path to base directory containing data
        """
        self.tokenizer = tokenizer
        self.dataframe = dataframe

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.dataframe.iloc[idx]
        
        text = row['text']

        encoding = self.tokenizer(text, return_tensors='pt')

        label = torch.tensor(row['sentiment_label'])

        encoding['input_ids'] = encoding['input_ids'].squeeze(0)
        encoding['attention_mask'] = encoding['attention_mask'].squeeze(0)

        return encoding, label

def collate_multimodal_batch(batch):
    """
    Custom collate function for multimodal data
    Handles batching of images, texts, and labels
    """
    images = torch.stack([item['image'] for item in batch])
    texts = [item['text'] for item in batch]
    labels = torch.tensor([item['label'] for item in batch])
    image_paths = [item['image_path'] for item in batch]
    
    return {
        'images': images,
        'texts': texts,
        'labels': labels,
        'image_paths': image_paths
    }


def test_dataset():
    """Test dataset functionality"""
    print("Testing MultimodalSentimentDataset...")
    
    # Create dummy dataframe
    dummy_data = {
        'image_path': ['test1.jpg', 'test2.jpg', 'test3.jpg'],
        'text': ['This is great!', 'Not good', 'Just okay'],
        'sentiment_label': [2, 0, 1],
        'dataset': ['test', 'test', 'test']
    }
    df = pd.DataFrame(dummy_data)
    
    # Create dataset (will fail on images, but tests structure)
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    
    try:
        dataset = MultimodalSentimentDataset(
            df, 
            image_transform=transform,
            filter_missing=False
        )
        
        print(f"Dataset length: {len(dataset)}")
        print(f"Dataset info: {dataset.get_dataset_info()}")
        
    except Exception as e:
        print(f"Expected error (dummy data): {e}")
    
    print("\nDataset test completed!")


if __name__ == "__main__":
    test_dataset()
