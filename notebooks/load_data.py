# -*- coding: utf-8 -*-
"""
Data Collection and Loading Module - FIXED VERSION
Handles downloading and loading MVSA-Single, MVSA-Multiple, and Twitter datasets
"""

import kagglehub
import os
from collections import Counter
import shutil
import pandas as pd
from PIL import Image
from pathlib import Path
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
    
    def load_mvsa_single(self, max_samples=None) -> pd.DataFrame:
        """
        Load MVSA-Single dataset
        Format: ID\ttext,image where text and image are sentiment labels
        Returns: DataFrame with columns [image_path, text, sentiment_label]
        """
        print("Loading MVSA-Single dataset...")
        dataset_path = self.raw_path / 'mvsa-single' / 'MVSA_Single'
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"MVSA-Single not found at {dataset_path}")
        
        data_list = []
        label_file = dataset_path / 'labelResultAll.txt'
        
        if not label_file.exists():
            raise FileNotFoundError(f"Label file not found: {label_file}")
        
        # Read labels
        with open(label_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
            for line in lines[1:]:  # Skip header
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    is_usable_data = True

                    img_id = parts[0].strip()
                    labels = parts[1].strip()
                    
                    # Parse "text,image" format
                    label_parts = labels.split(',')
                    if len(label_parts) >= 2:
                        text_sentiment = label_parts[0].strip()
                        image_sentiment = label_parts[1].strip()
                    else:
                        text_sentiment = labels
                        image_sentiment = labels

                    # Case text image mismatch
                    if (text_sentiment == 'positive' and image_sentiment == 'negative') or \
                        (text_sentiment == 'negative' and image_sentiment == 'positive'):
                        is_usable_data = False
                    
                    # Get paths
                    text_path = dataset_path / 'data' / f"{img_id}.txt"
                    img_path = dataset_path / 'data' / f"{img_id}.jpg"
                    
                    # Read text content
                    text_content = ""
                    if text_path.exists():
                        try:
                            with open(text_path, 'r', encoding='utf-8', errors='ignore') as tf:
                                text_content = tf.read().strip()
                        except Exception as e:
                            print(f"  Error reading text file {img_id}: {e}")
                    
                    # Check if image exists
                    if img_path.exists() and text_content and is_usable_data:
                        combined_sentiment = calculate_ground_truth_sentiment(text_sentiment.lower(), image_sentiment.lower())

                        data_list.append({
                            'image_path': str(img_path),
                            'text': text_content,
                            'text_sentiment': text_sentiment.lower(),
                            'image_sentiment': image_sentiment.lower(),
                            'combined_sentiment': combined_sentiment,
                            'sentiment_label': self.sentiment_map.get(combined_sentiment, 1),
                            'dataset': 'mvsa-single'
                        })
                
                # Limit samples if specified
                if max_samples and len(data_list) >= max_samples:
                    break
        
        df = pd.DataFrame(data_list)
        print(f"  Loaded {len(df)} samples from MVSA-Single")
        return df
    
    def load_mvsa_multiple(self, max_samples=None) -> pd.DataFrame:
        """
        Load MVSA-Multiple dataset
        Format: ID\ttext,image\ttext,image\ttext,image (3 annotators)
        Returns: DataFrame with columns [image_path, text, sentiment_label]
        """
        print("Loading MVSA-Multiple dataset...")
        dataset_path = self.raw_path / 'mvsa-multiple' / 'MVSA'
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"MVSA-Multiple not found at {dataset_path}")
        
        data_list = []
        label_file = dataset_path / 'labelResultAll.txt'
        
        if not label_file.exists():
            raise FileNotFoundError(f"Label file not found: {label_file}")
        
        # Read labels
        with open(label_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
            for line in lines[1:]:  # Skip header
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    is_usable_data = True

                    img_id = parts[0].strip()
                    
                    # Parse multiple annotations
                    annotations = parts[1:4]

                    # Parse "text,image" format
                    text_annotations = []
                    image_annotations = []

                    for annotation in annotations:
                        label_parts = annotation.strip().split(',')
                        text_annotations.append(label_parts[0].strip())
                        image_annotations.append(label_parts[1].strip())

                    text_sentiment = labels_majority_vote(text_annotations)
                    image_sentiment = labels_majority_vote(image_annotations)
                    
                    # Case no majority vote
                    if text_sentiment == None or image_sentiment == None:
                        is_usable_data = False
                    
                    # Case text image mismatch
                    if (text_sentiment == 'positive' and image_sentiment == 'negative') or \
                        (text_sentiment == 'negative' and image_sentiment == 'positive'):
                        is_usable_data = False

                    # Get paths
                    text_path = dataset_path / 'data' / f"{img_id}.txt"
                    img_path = dataset_path / 'data' / f"{img_id}.jpg"
                    
                    # Read text content
                    text_content = ""
                    if text_path.exists():
                        try:
                            with open(text_path, 'r', encoding='utf-8', errors='ignore') as tf:
                                text_content = tf.read().strip()
                        except Exception as e:
                            print(f"  Error reading text file {img_id}: {e}")
                    
                    # Check if image exists
                    if img_path.exists() and text_content and is_usable_data:
                        combined_sentiment = calculate_ground_truth_sentiment(text_sentiment.lower(), image_sentiment.lower())

                        data_list.append({
                            'image_path': str(img_path),
                            'text': text_content,
                            'text_sentiment': text_sentiment.lower(),
                            'image_sentiment': image_sentiment.lower(),
                            'combined_sentiment': combined_sentiment,
                            'sentiment_label': self.sentiment_map.get(combined_sentiment, 1),
                            'dataset': 'mvsa-multiple'
                        })
                
                # Limit samples if specified
                if max_samples and len(data_list) >= max_samples:
                    break
        
        df = pd.DataFrame(data_list)
        print(f"  Loaded {len(df)} samples from MVSA-Multiple")
        return df
    
    def load_twitter_data(self, max_samples=None) -> pd.DataFrame:
        """
        Load Twitter dataset from LabeledText.xlsx
        Columns: 'File Name', 'Caption', 'LABEL'
        Images are organized in sentiment folders: Negative/, Neutral/, positive/
        Returns: DataFrame with columns [image_path, text, sentiment_label]
        """
        print("Loading Twitter dataset...")
        dataset_path = self.raw_path / 'twitter-data'
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"Twitter data not found at {dataset_path}")
        
        data_list = []
        
        # Read the Excel file with labels
        excel_file = dataset_path / 'LabeledText.xlsx'
        
        if excel_file.exists():
            try:
                df = pd.read_excel(excel_file)
                print(f"  Excel columns: {df.columns.tolist()}")
                
                # Iterate through rows using the correct column names
                for idx, row in df.iterrows():
                    # Get values from specific columns
                    img_filename = str(row['File Name']) if 'File Name' in row else None
                    text_content = str(row['Caption']) if 'Caption' in row else None
                    sentiment = str(row['LABEL']) if 'LABEL' in row else None
                    
                    # Skip if any required field is missing or NaN
                    if not img_filename or not text_content or not sentiment:
                        continue
                    if img_filename == 'nan' or text_content == 'nan' or sentiment == 'nan':
                        continue
                    
                    # Convert filename: "1.txt" -> "1.jpg"
                    img_id = img_filename.replace('.txt', '').replace('.jpg', '').replace('.png', '')
                    img_file = f"{img_id}.jpg"
                    
                    # Map sentiment to folder name (note: folder names have different capitalization)
                    sentiment_lower = sentiment.lower()
                    sentiment_folders = {
                        'negative': 'Negative',
                        'neutral': 'Neutral',
                        'positive': 'positive'  # Note: lowercase in actual folder
                    }
                    
                    folder_name = sentiment_folders.get(sentiment_lower, 'Neutral')
                    
                    # Try to find the image in the sentiment-specific folder
                    img_path = None
                    possible_paths = [
                        dataset_path / 'Images' / 'Images' / folder_name / img_file,
                        # Fallback to other folders if not found
                        dataset_path / 'Images' / 'Images' / 'Negative' / img_file,
                        dataset_path / 'Images' / 'Images' / 'Neutral' / img_file,
                        dataset_path / 'Images' / 'Images' / 'positive' / img_file,
                    ]
                    
                    for path in possible_paths:
                        if path.exists():
                            img_path = str(path)
                            break
                    
                    # Only add if we found the image
                    if img_path:
                        data_list.append({
                            'image_path': img_path,
                            'text': text_content,
                            'sentiment': sentiment_lower,
                            'sentiment_label': self.sentiment_map.get(sentiment_lower, 1),
                            'dataset': 'twitter'
                        })
                    
                    # Limit samples if specified
                    if max_samples and len(data_list) >= max_samples:
                        break
                        
            except Exception as e:
                print(f"  Error reading Excel file: {e}")
                import traceback
                traceback.print_exc()
        
        df = pd.DataFrame(data_list)
        print(f"  Loaded {len(df)} samples from Twitter dataset")
        return df
    
    def load_all_datasets(self, max_samples_per_dataset=None) -> pd.DataFrame:
        """
        Load all datasets and combine them
        Returns: Combined DataFrame
        """
        print("\n" + "="*50)
        print("Loading All Datasets")
        print("="*50 + "\n")
        
        datasets = []
        
        try:
            df_single = self.load_mvsa_single(max_samples=max_samples_per_dataset)
            datasets.append(df_single)
        except Exception as e:
            print(f"Failed to load MVSA-Single: {e}")
        
        try:
            df_multiple = self.load_mvsa_multiple(max_samples=max_samples_per_dataset)
            datasets.append(df_multiple)
        except Exception as e:
            print(f"Failed to load MVSA-Multiple: {e}")
        
        try:
            df_twitter = self.load_twitter_data(max_samples=max_samples_per_dataset)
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
    
    def validate_dataset(self, df: pd.DataFrame) -> dict:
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
    
def calculate_ground_truth_sentiment(text_sentiment, image_sentiment):
    """
    Function to calculate ground truth labels
    """
    if text_sentiment == image_sentiment:
        ground_truth_label = text_sentiment
    elif text_sentiment == 'neutral':
        ground_truth_label = image_sentiment
    elif image_sentiment == 'neutral':
        ground_truth_label = text_sentiment
    else:
        ground_truth_label = 'neutral'
    return ground_truth_label


def labels_majority_vote(labels):
    """
    Given a list of sentiments, returns the majority
    """
    counter = Counter(labels)
    most_common = counter.most_common()
    if len(most_common) == 1:
        # All agree
        return most_common[0][0]
    elif most_common[0][1] > most_common[1][1]:
        # Clear majority
        return most_common[0][0]
    else:
        # Tie (e.g. 1/1/1 or 1/2/0 tie)
        return None


def main():
    """Main execution function"""
    print("="*60)
    print("MULTIMODAL SENTIMENT ANALYSIS - DATA COLLECTION (FIXED)")
    print("="*60 + "\n")
    
    # Step 1: Download datasets
    collector = DataCollector()
    collector.download_datasets()
    
    print("\n" + "="*60 + "\n")
    
    # Step 2: Load datasets (limit to 1000 per dataset for testing)
    loader = DataLoader()
    combined_df = loader.load_all_datasets(max_samples_per_dataset=1000)
    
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