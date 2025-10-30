"""
Attention-Based Fusion Model
Combines textual and visual features using attention mechanism
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention mechanism
    Allows text and image features to attend to each other
    """
    
    def __init__(self, text_dim=768, visual_dim=512, hidden_dim=512, num_heads=8):
        """
        Args:
            text_dim: Dimension of text features
            visual_dim: Dimension of visual features
            hidden_dim: Hidden dimension for attention
            num_heads: Number of attention heads
        """
        super(CrossModalAttention, self).__init__()
        
        self.text_dim = text_dim
        self.visual_dim = visual_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # Project features to common dimension
        self.text_projection = nn.Linear(text_dim, hidden_dim)
        self.visual_projection = nn.Linear(visual_dim, hidden_dim)
        
        # Multi-head attention
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        
        # Layer normalization
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
    
    def forward(self, text_features, visual_features):
        """
        Args:
            text_features: [batch_size, text_dim]
            visual_features: [batch_size, visual_dim]
            
        Returns:
            fused_features: [batch_size, hidden_dim * 2]
            attention_weights: Attention weights for visualization
        """
        batch_size = text_features.size(0)
        
        # Project to common dimension
        text_proj = self.text_projection(text_features)  # [batch, hidden_dim]
        visual_proj = self.visual_projection(visual_features)  # [batch, hidden_dim]
        
        # Add sequence dimension for attention
        text_proj = text_proj.unsqueeze(1)  # [batch, 1, hidden_dim]
        visual_proj = visual_proj.unsqueeze(1)  # [batch, 1, hidden_dim]
        
        # Text attending to visual
        text_attended, text_attn_weights = self.multihead_attn(
            query=text_proj,
            key=visual_proj,
            value=visual_proj
        )
        text_attended = self.layer_norm1(text_proj + text_attended)
        
        # Visual attending to text
        visual_attended, visual_attn_weights = self.multihead_attn(
            query=visual_proj,
            key=text_proj,
            value=text_proj
        )
        visual_attended = self.layer_norm1(visual_proj + visual_attended)
        
        # Feed-forward
        text_attended = self.layer_norm2(text_attended + self.ffn(text_attended))
        visual_attended = self.layer_norm2(visual_attended + self.ffn(visual_attended))
        
        # Remove sequence dimension
        text_attended = text_attended.squeeze(1)  # [batch, hidden_dim]
        visual_attended = visual_attended.squeeze(1)  # [batch, hidden_dim]
        
        # Concatenate attended features
        fused_features = torch.cat([text_attended, visual_attended], dim=1)
        
        return fused_features, (text_attn_weights, visual_attn_weights)


class ModalityGating(nn.Module):
    """
    Gating mechanism to dynamically weight modalities
    Learns which modality is more reliable for each sample
    """
    
    def __init__(self, text_dim=768, visual_dim=512):
        super(ModalityGating, self).__init__()
        
        combined_dim = text_dim + visual_dim
        
        # Gating network
        self.gate_network = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),  # 2 gates: one for text, one for visual
            nn.Sigmoid()
        )
    
    def forward(self, text_features, visual_features):
        """
        Args:
            text_features: [batch_size, text_dim]
            visual_features: [batch_size, visual_dim]
            
        Returns:
            gated_text: Gated text features
            gated_visual: Gated visual features
            gates: Gate values for analysis
        """
        # Concatenate features
        combined = torch.cat([text_features, visual_features], dim=1)
        
        # Compute gates
        gates = self.gate_network(combined)  # [batch, 2]
        text_gate = gates[:, 0:1]  # [batch, 1]
        visual_gate = gates[:, 1:2]  # [batch, 1]
        
        # Apply gates
        gated_text = text_features * text_gate
        gated_visual = visual_features * visual_gate
        
        return gated_text, gated_visual, gates


class AttentionFusionModel(nn.Module):
    """
    Complete attention-based multimodal fusion model
    Combines text and visual features with attention mechanism
    """
    
    def __init__(self,
                 text_dim=768,
                 visual_dim=512,
                 hidden_dim=512,
                 num_classes=3,
                 num_heads=8,
                 use_gating=True,
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Args:
            text_dim: Dimension of text features (e.g., from RoBERTa)
            visual_dim: Dimension of visual features (e.g., from RegNet)
            hidden_dim: Hidden dimension for fusion
            num_classes: Number of sentiment classes
            num_heads: Number of attention heads
            use_gating: Whether to use modality gating
            device: Device to run on
        """
        super(AttentionFusionModel, self).__init__()
        
        self.text_dim = text_dim
        self.visual_dim = visual_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.use_gating = use_gating
        self.device = device
        
        # Modality gating (optional)
        if use_gating:
            self.gating = ModalityGating(text_dim, visual_dim)
        
        # Cross-modal attention
        self.cross_attention = CrossModalAttention(
            text_dim=text_dim,
            visual_dim=visual_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads
        )
        
        # Fusion classifier
        fusion_input_dim = hidden_dim * 2  # Concatenated attended features
        
        self.fusion_classifier = nn.Sequential(
            nn.Linear(fusion_input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # Additional classifier for gated features (if using gating)
        if use_gating:
            gated_input_dim = text_dim + visual_dim
            self.gated_classifier = nn.Sequential(
                nn.Linear(gated_input_dim, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, num_classes)
            )
        
        self.to(device)
    
    def forward(self, text_features, visual_features, return_attention=False):
        """
        Forward pass
        
        Args:
            text_features: [batch_size, text_dim]
            visual_features: [batch_size, visual_dim]
            return_attention: Whether to return attention weights
            
        Returns:
            logits: [batch_size, num_classes]
            attention_weights: (optional) Attention weights
            gates: (optional) Gate values
        """
        gates = None
        
        # Apply gating if enabled
        if self.use_gating:
            gated_text, gated_visual, gates = self.gating(text_features, visual_features)
            
            # Get prediction from gated features
            gated_combined = torch.cat([gated_text, gated_visual], dim=1)
            gated_logits = self.gated_classifier(gated_combined)
        else:
            gated_text = text_features
            gated_visual = visual_features
        
        # Cross-modal attention
        fused_features, attention_weights = self.cross_attention(gated_text, gated_visual)
        
        # Final classification
        fusion_logits = self.fusion_classifier(fused_features)
        
        # Combine predictions if using gating
        if self.use_gating:
            # Weighted combination of predictions
            logits = 0.6 * fusion_logits + 0.4 * gated_logits
        else:
            logits = fusion_logits
        
        if return_attention:
            return logits, attention_weights, gates
        return logits
    
    def predict(self, text_features, visual_features):
        """
        Predict sentiment labels
        
        Args:
            text_features: Text feature tensor
            visual_features: Visual feature tensor
            
        Returns:
            predictions: Predicted class labels
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(text_features, visual_features)
            predictions = torch.argmax(logits, dim=1)
        return predictions
    
    def predict_proba(self, text_features, visual_features):
        """
        Predict sentiment probabilities
        
        Args:
            text_features: Text feature tensor
            visual_features: Visual feature tensor
            
        Returns:
            probabilities: Probability distribution over classes
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(text_features, visual_features)
            probabilities = torch.softmax(logits, dim=1)
        return probabilities
    
    def get_attention_weights(self, text_features, visual_features):
        """
        Get attention weights for visualization
        
        Args:
            text_features: Text feature tensor
            visual_features: Visual feature tensor
            
        Returns:
            attention_weights: Tuple of (text_attn, visual_attn)
            gates: Gate values (if gating enabled)
        """
        self.eval()
        with torch.no_grad():
            _, attention_weights, gates = self.forward(
                text_features, 
                visual_features, 
                return_attention=True
            )
        return attention_weights, gates


class SimpleConcatenationFusion(nn.Module):
    """
    Simple baseline: concatenate text and visual features
    """
    
    def __init__(self,
                 text_dim=768,
                 visual_dim=512,
                 num_classes=3,
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        super(SimpleConcatenationFusion, self).__init__()
        
        self.device = device
        combined_dim = text_dim + visual_dim
        
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        self.to(device)
    
    def forward(self, text_features, visual_features):
        combined = torch.cat([text_features, visual_features], dim=1)
        logits = self.classifier(combined)
        return logits


def test_attention_fusion():
    """Test function for attention fusion model"""
    print("Testing Attention-Based Fusion Model...")
    
    batch_size = 8
    text_dim = 768
    visual_dim = 512
    num_classes = 3
    
    # Create dummy features
    text_features = torch.randn(batch_size, text_dim)
    visual_features = torch.randn(batch_size, visual_dim)
    
    # Test attention fusion model
    model = AttentionFusionModel(
        text_dim=text_dim,
        visual_dim=visual_dim,
        hidden_dim=512,
        num_classes=num_classes,
        use_gating=True
    )
    
    print(f"Model initialized on device: {model.device}")
    
    # Move features to device
    text_features = text_features.to(model.device)
    visual_features = visual_features.to(model.device)
    
    # Forward pass
    logits = model(text_features, visual_features)
    print(f"Output logits shape: {logits.shape}")
    
    # Predictions
    predictions = model.predict(text_features, visual_features)
    print(f"Predictions shape: {predictions.shape}")
    print(f"Sample predictions: {predictions}")
    
    # Probabilities
    probabilities = model.predict_proba(text_features, visual_features)
    print(f"Probabilities shape: {probabilities.shape}")
    print(f"Sample probabilities:\n{probabilities[:3]}")
    
    # Attention weights
    attention_weights, gates = model.get_attention_weights(text_features, visual_features)
    print(f"\nAttention weights retrieved successfully")
    if gates is not None:
        print(f"Gate values shape: {gates.shape}")
        print(f"Sample gates:\n{gates[:3]}")
    
    # Test simple concatenation baseline
    print("\n" + "="*50)
    print("Testing Simple Concatenation Fusion...")
    simple_model = SimpleConcatenationFusion(
        text_dim=text_dim,
        visual_dim=visual_dim,
        num_classes=num_classes
    )
    
    simple_logits = simple_model(text_features, visual_features)
    print(f"Simple fusion output shape: {simple_logits.shape}")
    
    print("\nAttention fusion model test completed successfully!")


if __name__ == "__main__":
    test_attention_fusion()