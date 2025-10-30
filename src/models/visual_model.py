"""
Visual Feature Extraction Model
Uses RegNet (or ResNet as alternative) for extracting visual features from images
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from typing import Union, List
import warnings
warnings.filterwarnings('ignore')

# SSL FIX for macOS - uncomment if you get certificate errors
# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context


class VisualFeatureExtractor(nn.Module):
    """
    Visual feature extraction using pre-trained CNN
    Default: RegNet (or ResNet50 as fallback)
    """
    
    def __init__(self, 
                 model_name='regnet_y_400mf',
                 feature_dim=512,
                 freeze_backbone=True,
                 use_pretrained=True,
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Args:
            model_name: Name of the pretrained model ('regnet_y_400mf', 'resnet50', etc.)
            feature_dim: Dimension of output feature vector
            freeze_backbone: Whether to freeze pretrained weights
            use_pretrained: Whether to load pretrained weights (set False for testing)
            device: Device to run model on
        """
        super(VisualFeatureExtractor, self).__init__()
        
        self.device = device
        self.feature_dim = feature_dim
        self.model_name = model_name
        self.use_pretrained = use_pretrained
        
        # Load pretrained model
        self.backbone = self._load_backbone(model_name, use_pretrained)
        
        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Get backbone output dimension
        backbone_out_dim = self._get_backbone_output_dim()
        
        # Feature projection layer
        self.feature_projection = nn.Sequential(
            nn.Linear(backbone_out_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, feature_dim),
            nn.ReLU()
        )
        
        # Image preprocessing
        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        self.to(device)
    
    def _load_backbone(self, model_name, use_pretrained=True):
        """Load pretrained backbone model"""
        try:
            if 'regnet' in model_name.lower():
                # Try to load RegNet
                if model_name == 'regnet_y_400mf':
                    backbone = models.regnet_y_400mf(pretrained=use_pretrained)
                elif model_name == 'regnet_y_800mf':
                    backbone = models.regnet_y_800mf(pretrained=use_pretrained)
                else:
                    backbone = models.regnet_y_400mf(pretrained=use_pretrained)
                
                # Remove classifier
                backbone = nn.Sequential(*list(backbone.children())[:-1])
                
            elif 'resnet' in model_name.lower():
                if model_name == 'resnet50':
                    backbone = models.resnet50(pretrained=use_pretrained)
                elif model_name == 'resnet101':
                    backbone = models.resnet101(pretrained=use_pretrained)
                else:
                    backbone = models.resnet50(pretrained=use_pretrained)
                
                # Remove classifier
                backbone = nn.Sequential(*list(backbone.children())[:-1])
            
            elif 'vgg' in model_name.lower():
                backbone = models.vgg16(pretrained=use_pretrained)
                backbone = backbone.features
            
            else:
                # Default to ResNet50
                print(f"Model {model_name} not recognized, using ResNet50")
                backbone = models.resnet50(pretrained=use_pretrained)
                backbone = nn.Sequential(*list(backbone.children())[:-1])
            
            return backbone
        
        except Exception as e:
            print(f"Error loading {model_name}: {e}")
            print("Falling back to ResNet50 without pretrained weights")
            backbone = models.resnet50(pretrained=False)
            return nn.Sequential(*list(backbone.children())[:-1])
    
    def _get_backbone_output_dim(self):
        """Get output dimension of backbone"""
        dummy_input = torch.randn(1, 3, 224, 224).to(self.device)
        with torch.no_grad():
            output = self.backbone(dummy_input)
            output = output.view(output.size(0), -1)
        return output.shape[1]
    
    def preprocess_image(self, image: Union[str, Image.Image, np.ndarray]) -> torch.Tensor:
        """
        Preprocess image for model input
        
        Args:
            image: Image path, PIL Image, or numpy array
            
        Returns:
            Preprocessed image tensor
        """
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert('RGB')
        elif not isinstance(image, Image.Image):
            raise ValueError("Image must be path, PIL Image, or numpy array")
        
        return self.preprocess(image)
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract visual features
        
        Args:
            images: Batch of preprocessed images [batch_size, 3, 224, 224]
            
        Returns:
            Visual features [batch_size, feature_dim]
        """
        # Extract backbone features
        features = self.backbone(images)
        
        # Flatten
        features = features.view(features.size(0), -1)
        
        # Project to desired dimension
        features = self.feature_projection(features)
        
        return features
    
    def extract_features_from_path(self, image_path: str) -> torch.Tensor:
        """
        Extract features from image path
        
        Args:
            image_path: Path to image file
            
        Returns:
            Feature vector [feature_dim]
        """
        self.eval()
        with torch.no_grad():
            image = self.preprocess_image(image_path)
            image = image.unsqueeze(0).to(self.device)
            features = self.forward(image)
            return features.squeeze(0)
    
    def extract_features_batch(self, image_paths: List[str]) -> torch.Tensor:
        """
        Extract features from multiple images
        
        Args:
            image_paths: List of image paths
            
        Returns:
            Feature matrix [num_images, feature_dim]
        """
        self.eval()
        features_list = []
        
        with torch.no_grad():
            for path in image_paths:
                try:
                    image = self.preprocess_image(path)
                    image = image.unsqueeze(0).to(self.device)
                    features = self.forward(image)
                    features_list.append(features.cpu())
                except Exception as e:
                    print(f"Error processing {path}: {e}")
                    # Add zero features for failed images
                    features_list.append(torch.zeros(1, self.feature_dim))
        
        return torch.cat(features_list, dim=0)


class VisualSentimentModel(nn.Module):
    """
    Complete visual sentiment analysis model
    Feature extraction + Classification
    """
    
    def __init__(self,
                 num_classes=3,
                 feature_dim=512,
                 model_name='regnet_y_400mf',
                 freeze_backbone=True,
                 use_pretrained=True,
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Args:
            num_classes: Number of sentiment classes (3: positive, neutral, negative)
            feature_dim: Dimension of feature vector
            model_name: Pretrained model name
            freeze_backbone: Whether to freeze backbone
            use_pretrained: Whether to use pretrained weights
            device: Device to run on
        """
        super(VisualSentimentModel, self).__init__()
        
        self.num_classes = num_classes
        self.device = device
        
        # Feature extractor
        self.feature_extractor = VisualFeatureExtractor(
            model_name=model_name,
            feature_dim=feature_dim,
            freeze_backbone=freeze_backbone,
            use_pretrained=use_pretrained,
            device=device
        )
        
        # Sentiment classifier
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
        self.to(device)
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            images: Batch of images [batch_size, 3, 224, 224]
            
        Returns:
            Logits [batch_size, num_classes]
        """
        # Extract features
        features = self.feature_extractor(images)
        
        # Classify
        logits = self.classifier(features)
        
        return logits
    
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """
        Predict sentiment labels
        
        Args:
            images: Batch of images
            
        Returns:
            Predicted labels
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(images)
            predictions = torch.argmax(logits, dim=1)
        return predictions
    
    def predict_proba(self, images: torch.Tensor) -> torch.Tensor:
        """
        Predict sentiment probabilities
        
        Args:
            images: Batch of images
            
        Returns:
            Probability distribution [batch_size, num_classes]
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(images)
            probabilities = torch.softmax(logits, dim=1)
        return probabilities


def test_visual_model():
    """Test function for visual model"""
    print("Testing Visual Feature Extractor...")
    print("Note: Using model WITHOUT pretrained weights for testing")
    
    # Initialize model WITHOUT pretrained weights (to avoid SSL errors)
    model = VisualFeatureExtractor(
        model_name='regnet_y_400mf',
        feature_dim=512,
        use_pretrained=False  # Set to False for testing without SSL issues
    )
    
    print(f"Model initialized on device: {model.device}")
    print(f"Feature dimension: {model.feature_dim}")
    
    # Test with dummy input
    dummy_input = torch.randn(4, 3, 224, 224).to(model.device)
    features = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output features shape: {features.shape}")
    
    # Test sentiment model
    print("\nTesting Visual Sentiment Model...")
    sentiment_model = VisualSentimentModel(
        num_classes=3, 
        feature_dim=512,
        use_pretrained=False  # Set to False for testing
    )
    
    logits = sentiment_model(dummy_input)
    predictions = sentiment_model.predict(dummy_input)
    probabilities = sentiment_model.predict_proba(dummy_input)
    
    print(f"Logits shape: {logits.shape}")
    print(f"Predictions shape: {predictions.shape}")
    print(f"Probabilities shape: {probabilities.shape}")
    print(f"Sample predictions: {predictions}")
    print(f"Sample probabilities:\n{probabilities}")
    
    print("\n✓ Visual model test completed successfully!")
    print("\nNote: For actual training, set use_pretrained=True to load pretrained weights")


if __name__ == "__main__":
    test_visual_model()