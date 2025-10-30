# -*- coding: utf-8 -*-
"""
Data Collection and Loading Module
Handles downloading and loading MVSA-Single, MVSA-Multiple, and Twitter datasets
"""

import kagglehub
import os
import shutil
import pandas as pd
import json
from PIL import Image
from pathlib import Path
import numpy as np
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class DataCollector:
    """Handles data collection and organization"""
    
    def __init__(self, base_path='data'):
        self.base_path = Path(base_path)
        self.raw_path = self.base_path / 'raw'
        self.processed_path = self.base_path / 'processed'
        
        # Create directories if they don't exist
        self.raw_path.mkdir(parents=True, exist_ok=True)
        self.processed_path.mkdir(parents=True, exist_ok=True)
    
    def download_datasets(self):
        """Download all required datasets from Kaggle"""
        print("Starting dataset downloads...")
        
        # Download datasets
        mvsa_single = kagglehub.dataset_download('vincemarcs/mvsasingle')
        mvsa_multiple = kagglehub.dataset_download('vincemarcs/mvsamultiple')
        twitter_data = kagglehub.dataset_download("dunyajasim/twitter-dataset-for-sentiment-analysis")
        
        print(f'Downloaded mvsa-single to {mvsa_single}')
        print(f'Downloaded mvsa-multiple to {mvsa_multiple}')
        print(f'Downloaded twitter data to {twitter_data}')
        
        # Copy to organized structure
        self._copy_dataset(mvsa_single, 'mvsa-single')
        self._copy_dataset(mvsa_multiple, 'mvsa-multiple')
        self._copy_dataset(twitter_data, 'twitter-data')
        
        print("All datasets downloaded and organized!")
        return True
    
    def _copy_dataset(self, source, dest_name):
        """Copy dataset to raw directory"""
        dest = self.raw_path / dest_name
        if dest.exists():
            print(f"  {dest_name} already exists, skipping copy...")
            return
        
        try:
            shutil.copytree(source, dest)
            print(f"  Copied {dest_name} successfully")
        except Exception as e:
            print(f"  Error copying {dest_name}: {e}")


class DataLoader:
    """Handles loading and preprocessing of datasets"""
    
    def __init__(self, base_path='data'):
        self.base_path = Path(base_path)
        self.raw_path = self.base_path / 'raw'
        
        # Sentiment label mapping
        self.sentiment_map = {
            'positive': 2,
            'neutral': 1,
            'negative': 0,
            'pos': 2,
            'neu': 1,
            'neg': 0
        }
    
    def load_mvsa_single(self) -> pd.DataFrame:
        """
        Load MVSA-Single dataset
        Returns: DataFrame with columns [image_path, text, sentiment_label]
        """
        print("Loading MVSA-Single dataset...")
        dataset_path = self.raw_path / 'mvsa-single'
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"MVSA-Single not found at {dataset_path}")
        
        data_list = []
        
        # Look for data files (txt or csv)
        for file in dataset_path.glob('*.txt'):
            try:
                # Read annotation file
                with open(file, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split('\t')
                        if len(parts) >= 3:
                            img_id, text, sentiment = parts[0], parts[1], parts[2]
                            img_path = dataset_path / 'data' / f"{img_id}.jpg"
                            
                            if img_path.exists():
                                data_list.append({
                                    'image_path': str(img_path),
                                    'text': text,
                                    'sentiment': sentiment.lower(),
                                    'sentiment_label': self.sentiment_map.get(sentiment.lower(), 1),
                                    'dataset': 'mvsa-single'
                                })
            except Exception as e:
                print(f"  Error reading {file}: {e}")
        
        # Alternative: look for images and match with labels
        if not data_list:
            data_list = self._load_from_structure(dataset_path, 'mvsa-single')
        
        df = pd.DataFrame(data_list)
        print(f"  Loaded {len(df)} samples from MVSA-Single")
        return df
    
    def load_mvsa_multiple(self) -> pd.DataFrame:
        """
        Load MVSA-Multiple dataset
        Returns: DataFrame with columns [image_path, text, sentiment_label]
        """
        print("Loading MVSA-Multiple dataset...")
        dataset_path = self.raw_path / 'mvsa-multiple'
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"MVSA-Multiple not found at {dataset_path}")
        
        data_list = []
        
        # Look for annotation files
        for file in dataset_path.glob('*.txt'):
            try:
                with open(file, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split('\t')
                        if len(parts) >= 3:
                            img_id, text, sentiment = parts[0], parts[1], parts[2]
                            img_path = dataset_path / 'data' / f"{img_id}.jpg"
                            
                            if img_path.exists():
                                data_list.append({
                                    'image_path': str(img_path),
                                    'text': text,
                                    'sentiment': sentiment.lower(),
                                    'sentiment_label': self.sentiment_map.get(sentiment.lower(), 1),
                                    'dataset': 'mvsa-multiple'
                                })
            except Exception as e:
                print(f"  Error reading {file}: {e}")
        
        if not data_list:
            data_list = self._load_from_structure(dataset_path, 'mvsa-multiple')
        
        df = pd.DataFrame(data_list)
        print(f"  Loaded {len(df)} samples from MVSA-Multiple")
        return df
    
    def load_twitter_data(self) -> pd.DataFrame:
        """
        Load Twitter dataset
        Returns: DataFrame with columns [image_path, text, sentiment_label]
        """
        print("Loading Twitter dataset...")
        dataset_path = self.raw_path / 'twitter-data'
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"Twitter data not found at {dataset_path}")
        
        data_list = []
        
        # Check for CSV file
        csv_files = list(dataset_path.glob('*.csv'))
        if csv_files:
            for csv_file in csv_files:
                try:
                    df = pd.read_csv(csv_file)
                    # Adapt column names based on actual structure
                    if 'text' in df.columns and 'sentiment' in df.columns:
                        for idx, row in df.iterrows():
                            data_list.append({
                                'image_path': None,  # Twitter text-only initially
                                'text': row['text'],
                                'sentiment': str(row['sentiment']).lower(),
                                'sentiment_label': self.sentiment_map.get(str(row['sentiment']).lower(), 1),
                                'dataset': 'twitter'
                            })
                except Exception as e:
                    print(f"  Error reading {csv_file}: {e}")
        
        if not data_list:
            data_list = self._load_from_structure(dataset_path, 'twitter')
        
        df = pd.DataFrame(data_list)
        print(f"  Loaded {len(df)} samples from Twitter dataset")
        return df
    
    def _load_from_structure(self, dataset_path: Path, dataset_name: str) -> List[Dict]:
        """
        Fallback method to load data by exploring directory structure
        """
        data_list = []
        
        # Look for images
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.gif']
        images = []
        for ext in image_extensions:
            images.extend(list(dataset_path.rglob(ext)))
        
        print(f"  Found {len(images)} images in {dataset_name}")
        
        # Create basic entries (will need manual annotation or matching)
        for img_path in images[:1000]:  # Limit for now
            data_list.append({
                'image_path': str(img_path),
                'text': '',  # To be filled
                'sentiment': 'neutral',
                'sentiment_label': 1,
                'dataset': dataset_name
            })
        
        return data_list
    
    def load_all_datasets(self) -> pd.DataFrame:
        """
        Load all datasets and combine them
        Returns: Combined DataFrame
        """
        print("\n" + "="*50)
        print("Loading All Datasets")
        print("="*50 + "\n")
        
        datasets = []
        
        try:
            df_single = self.load_mvsa_single()
            datasets.append(df_single)
        except Exception as e:
            print(f"Failed to load MVSA-Single: {e}")
        
        try:
            df_multiple = self.load_mvsa_multiple()
            datasets.append(df_multiple)
        except Exception as e:
            print(f"Failed to load MVSA-Multiple: {e}")
        
        try:
            df_twitter = self.load_twitter_data()
            datasets.append(df_twitter)
        except Exception as e:
            print(f"Failed to load Twitter data: {e}")
        
        if not datasets:
            raise ValueError("No datasets were loaded successfully")
        
        # Combine all datasets
        combined_df = pd.concat(datasets, ignore_index=True)
        
        print("\n" + "="*50)
        print(f"Total samples loaded: {len(combined_df)}")
        print("\nDataset distribution:")
        print(combined_df['dataset'].value_counts())
        print("\nSentiment distribution:")
        print(combined_df['sentiment_label'].value_counts())
        print("="*50 + "\n")
        
        return combined_df
    
    def validate_dataset(self, df: pd.DataFrame) -> Dict:
        """
        Validate the loaded dataset
        Returns: Dictionary with validation statistics
        """
        print("Validating dataset...")
        
        stats = {
            'total_samples': len(df),
            'missing_images': 0,
            'missing_text': 0,
            'valid_samples': 0,
            'corrupted_images': []
        }
        
        for idx, row in df.iterrows():
            # Check image
            if pd.isna(row['image_path']) or row['image_path'] == '':
                stats['missing_images'] += 1
            elif row['image_path']:
                if not Path(row['image_path']).exists():
                    stats['missing_images'] += 1
                else:
                    # Try to open image
                    try:
                        img = Image.open(row['image_path'])
                        img.verify()
                    except Exception as e:
                        stats['corrupted_images'].append(row['image_path'])
            
            # Check text
            if pd.isna(row['text']) or row['text'] == '':
                stats['missing_text'] += 1
            
            # Valid sample has both image and text
            if (not pd.isna(row['image_path']) and 
                row['image_path'] != '' and 
                Path(row['image_path']).exists() and
                not pd.isna(row['text']) and 
                row['text'] != ''):
                stats['valid_samples'] += 1
        
        print(f"\nValidation Results:")
        print(f"  Total samples: {stats['total_samples']}")
        print(f"  Valid samples: {stats['valid_samples']}")
        print(f"  Missing images: {stats['missing_images']}")
        print(f"  Missing text: {stats['missing_text']}")
        print(f"  Corrupted images: {len(stats['corrupted_images'])}")
        
        return stats
    
    def save_processed_data(self, df: pd.DataFrame, filename='combined_dataset.csv'):
        """Save processed dataset to CSV"""
        output_path = self.base_path / 'processed' / filename
        df.to_csv(output_path, index=False)
        print(f"\nProcessed data saved to: {output_path}")
        return output_path


def main():
    """Main execution function"""
    print("="*60)
    print("MULTIMODAL SENTIMENT ANALYSIS - DATA COLLECTION")
    print("="*60 + "\n")
    
    # Step 1: Download datasets
    collector = DataCollector()
    collector.download_datasets()
    
    print("\n" + "="*60 + "\n")
    
    # Step 2: Load datasets
    loader = DataLoader()
    combined_df = loader.load_all_datasets()
    
    # Step 3: Validate data
    stats = loader.validate_dataset(combined_df)
    
    # Step 4: Save processed data
    output_path = loader.save_processed_data(combined_df)
    
    print("\n" + "="*60)
    print("DATA COLLECTION COMPLETE!")
    print("="*60)
    
    return combined_df, stats


if __name__ == "__main__":
    df, stats = main()