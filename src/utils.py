"""
Utility functions for multimodal sentiment analysis
Image preprocessing, feature extraction helpers, and visualization
"""

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Optional, Union
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


class ImagePreprocessor:
    """
    Image preprocessing pipeline for sentiment analysis
    Includes resizing, normalization, and data augmentation
    """
    
    def __init__(self, 
                 image_size=224,
                 augment=False,
                 normalize=True):
        """
        Args:
            image_size: Target image size (will be image_size x image_size)
            augment: Whether to apply data augmentation
            normalize: Whether to normalize with ImageNet stats
        """
        self.image_size = image_size
        self.augment = augment
        self.normalize = normalize
        
        self.train_transform = self._get_train_transform()
        self.eval_transform = self._get_eval_transform()
    
    def _get_train_transform(self):
        """Get training transformation pipeline"""
        transform_list = []
        
        # Resize and crop
        transform_list.append(transforms.Resize(int(self.image_size * 1.15)))
        
        if self.augment:
            # Data augmentation
            transform_list.extend([
                transforms.RandomCrop(self.image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1
                ),
                transforms.RandomRotation(10),
            ])
        else:
            transform_list.append(transforms.CenterCrop(self.image_size))
        
        # Convert to tensor
        transform_list.append(transforms.ToTensor())
        
        # Normalization
        if self.normalize:
            transform_list.append(
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            )
        
        return transforms.Compose(transform_list)
    
    def _get_eval_transform(self):
        """Get evaluation transformation pipeline"""
        transform_list = [
            transforms.Resize(int(self.image_size * 1.15)),
            transforms.CenterCrop(self.image_size),
            transforms.ToTensor()
        ]
        
        if self.normalize:
            transform_list.append(
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            )
        
        return transforms.Compose(transform_list)
    
    def get_train_transform(self):
        """Get training transform"""
        return self.train_transform
    
    def get_eval_transform(self):
        """Get evaluation transform"""
        return self.eval_transform
    
    def preprocess_image(self, image_path: str, mode='eval') -> torch.Tensor:
        """
        Preprocess a single image
        
        Args:
            image_path: Path to image
            mode: 'train' or 'eval'
            
        Returns:
            Preprocessed image tensor
        """
        image = Image.open(image_path).convert('RGB')
        
        if mode == 'train':
            return self.train_transform(image)
        else:
            return self.eval_transform(image)
    
    def preprocess_batch(self, image_paths: List[str], mode='eval') -> torch.Tensor:
        """
        Preprocess a batch of images
        
        Args:
            image_paths: List of image paths
            mode: 'train' or 'eval'
            
        Returns:
            Batch of preprocessed images [batch_size, 3, H, W]
        """
        images = []
        for path in image_paths:
            try:
                img = self.preprocess_image(path, mode)
                images.append(img)
            except Exception as e:
                print(f"Error preprocessing {path}: {e}")
                # Add zero tensor for failed images
                images.append(torch.zeros(3, self.image_size, self.image_size))
        
        return torch.stack(images)


class FeatureExtractorHelper:
    """
    Helper class for extracting and saving features
    """
    
    def __init__(self, visual_model, device='cuda'):
        """
        Args:
            visual_model: Visual feature extraction model
            device: Device to run on
        """
        self.model = visual_model
        self.device = device
        self.model.to(device)
        self.model.eval()
    
    def extract_features_from_dataframe(self, 
                                       df: pd.DataFrame,
                                       batch_size: int = 32,
                                       save_path: Optional[str] = None) -> np.ndarray:
        """
        Extract visual features for all images in dataframe
        
        Args:
            df: DataFrame with 'image_path' column
            batch_size: Batch size for processing
            save_path: Optional path to save features
            
        Returns:
            Feature matrix [num_samples, feature_dim]
        """
        features_list = []
        
        image_paths = df['image_path'].tolist()
        num_batches = len(image_paths) // batch_size + (1 if len(image_paths) % batch_size != 0 else 0)
        
        print(f"Extracting features for {len(image_paths)} images...")
        
        with torch.no_grad():
            for i in range(num_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(image_paths))
                batch_paths = image_paths[start_idx:end_idx]
                
                # Extract features
                batch_features = self.model.extract_features_batch(batch_paths)
                features_list.append(batch_features.cpu().numpy())
                
                if (i + 1) % 10 == 0:
                    print(f"  Processed {end_idx}/{len(image_paths)} images")
        
        # Concatenate all features
        all_features = np.vstack(features_list)
        
        print(f"Feature extraction complete. Shape: {all_features.shape}")
        
        # Save if path provided
        if save_path:
            np.save(save_path, all_features)
            print(f"Features saved to {save_path}")
        
        return all_features
    
    def save_features_with_metadata(self,
                                    df: pd.DataFrame,
                                    features: np.ndarray,
                                    save_dir: str):
        """
        Save features along with metadata
        
        Args:
            df: DataFrame with sample information
            features: Feature matrix
            save_dir: Directory to save to
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save features
        np.save(save_dir / 'visual_features.npy', features)
        
        # Save metadata
        metadata = df[['image_path', 'text', 'sentiment_label']].copy()
        metadata.to_csv(save_dir / 'metadata.csv', index=False)
        
        print(f"Features and metadata saved to {save_dir}")


class VisualizationHelper:
    """
    Helper class for visualizing results and attention weights
    """
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, labels=['Negative', 'Neutral', 'Positive']):
        """Plot confusion matrix"""
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        return plt.gcf()
    
    @staticmethod
    def plot_training_history(history: Dict):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot loss
        axes[0].plot(history['train_loss'], label='Train Loss')
        axes[0].plot(history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot accuracy
        axes[1].plot(history['train_acc'], label='Train Accuracy')
        axes[1].plot(history['val_acc'], label='Val Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_attention_weights(text_attention, visual_attention, 
                              sample_text="Sample Text", 
                              image_path=None):
        """
        Visualize attention weights
        
        Args:
            text_attention: Attention weights for text
            visual_attention: Attention weights for visual
            sample_text: Text to display
            image_path: Optional image path to display
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot text attention
        if text_attention is not None:
            axes[0].bar(range(len(text_attention)), text_attention.flatten())
            axes[0].set_title('Text Attention Weights')
            axes[0].set_xlabel('Position')
            axes[0].set_ylabel('Attention Weight')
        
        # Plot visual attention
        if visual_attention is not None:
            axes[1].bar(range(len(visual_attention)), visual_attention.flatten())
            axes[1].set_title('Visual Attention Weights')
            axes[1].set_xlabel('Position')
            axes[1].set_ylabel('Attention Weight')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_modality_gates(gates: np.ndarray, 
                           labels=['Text', 'Visual']):
        """
        Visualize modality gate values
        
        Args:
            gates: Gate values [num_samples, 2]
            labels: Labels for modalities
        """
        plt.figure(figsize=(10, 6))
        
        # Plot distribution
        for i, label in enumerate(labels):
            plt.hist(gates[:, i], alpha=0.6, label=label, bins=30)
        
        plt.xlabel('Gate Value')
        plt.ylabel('Frequency')
        plt.title('Distribution of Modality Gate Values')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        return plt.gcf()
    
    @staticmethod
    def visualize_sample_predictions(images, texts, true_labels, pred_labels, 
                                    label_names=['Negative', 'Neutral', 'Positive'],
                                    num_samples=4):
        """
        Visualize sample predictions with images and text
        """
        fig, axes = plt.subplots(2, num_samples, figsize=(16, 8))
        
        for i in range(min(num_samples, len(images))):
            # Denormalize image
            img = images[i].cpu().numpy().transpose(1, 2, 0)
            img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img = np.clip(img, 0, 1)
            
            # Show image
            axes[0, i].imshow(img)
            axes[0, i].axis('off')
            axes[0, i].set_title(f'True: {label_names[true_labels[i]]}\n'
                                f'Pred: {label_names[pred_labels[i]]}')
            
            # Show text
            axes[1, i].text(0.5, 0.5, texts[i][:100] + '...', 
                          ha='center', va='center', wrap=True, fontsize=9)
            axes[1, i].axis('off')
        
        plt.tight_layout()
        return fig


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """
    Denormalize image tensor for visualization
    
    Args:
        tensor: Normalized image tensor [C, H, W]
        
    Returns:
        Denormalized numpy array [H, W, C]
    """
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)
    return img


def test_preprocessing():
    """Test preprocessing utilities"""
    print("Testing Image Preprocessor...")
    
    preprocessor = ImagePreprocessor(
        image_size=224,
        augment=True,
        normalize=True
    )
    
    print(f"Train transform: {preprocessor.get_train_transform()}")
    print(f"Eval transform: {preprocessor.get_eval_transform()}")
    
    print("\nPreprocessing utilities test completed!")


if __name__ == "__main__":
    test_preprocessing()