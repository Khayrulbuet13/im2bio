"""
SAM3 Feature Extractor
This module provides a wrapper around SAM3's image encoder for feature extraction.
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

# Add SAM3 to the path
sam3_path = Path(__file__).parents[2] / 'sam3'
if str(sam3_path) not in sys.path:
    sys.path.insert(0, str(sam3_path))

from sam3 import build_sam3_image_model


class SAM3FeatureExtractor(nn.Module):
    """
    Wrapper around SAM3 image encoder for feature extraction.
    Extracts features from the visual backbone and freezes all parameters.
    """
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu', 
                 bpe_path=None):
        super().__init__()
        self.device = device
        
        # Set BPE path if not provided
        if bpe_path is None:
            bpe_path = sam3_path / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        
        print(f"Loading SAM3 model on {device}...")
        # Build SAM3 model with segmentation disabled (we only need features)
        self.model = build_sam3_image_model(
            bpe_path=str(bpe_path),
            device=device,
            eval_mode=True,
            enable_segmentation=False,  # Don't need segmentation head
            enable_inst_interactivity=False,
        )
        
        # Freeze all parameters - we only extract features
        for param in self.model.parameters():
            param.requires_grad = False
        
        self.model.eval()
        print("SAM3 model loaded and frozen successfully!")
        
    def preprocess_image(self, image_path):
        """
        Preprocess image for SAM3.
        SAM3 expects images normalized to [-1, 1] with size 1008x1008.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed tensor of shape (1, 3, H, W)
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Resize to 1008x1008 (SAM3's expected input size)
        image = image.resize((1008, 1008), Image.BILINEAR)
        
        # Convert to tensor and normalize to [-1, 1]
        image_np = np.array(image).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1)
        
        # Normalize to [-1, 1] (SAM3 uses mean=0.5, std=0.5)
        image_tensor = (image_tensor - 0.5) / 0.5
        
        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0)
        
        return image_tensor
    
    @torch.no_grad()
    def extract_features(self, image_path):
        """
        Extract multi-scale features from an image using SAM3's frozen encoder.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Multi-scale feature array of shape (num_scales, feature_dim)
            Default: (4, 256) for 4 scales with 256-dim features each
        """
        # Preprocess image
        image_tensor = self.preprocess_image(image_path).to(self.device)
        
        # Extract multi-scale features from visual backbone
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            # Get visual features from backbone
            backbone_out = self.model.backbone.forward_image(image_tensor)
            
            # Get ALL pyramid features (4 scales)
            # backbone_fpn contains features at multiple scales:
            # Scale 4.0: (B, 256, 288, 288), Scale 2.0: (B, 256, 144, 144)
            # Scale 1.0: (B, 256, 72, 72),   Scale 0.5: (B, 256, 36, 36)
            pyramid_features = backbone_out['backbone_fpn']
            
            # Apply global average pooling to each scale
            pooled_scales = []
            for feat in pyramid_features:  # Each: (B, 256, H, W)
                pooled = feat.mean(dim=[-2, -1])  # (B, 256)
                pooled_scales.append(pooled)
            
            # Stack all scales: (B, num_scales, 256)
            multi_scale_features = torch.stack(pooled_scales, dim=1)  # (1, 4, 256)
        
        # Convert to CPU and numpy
        features = multi_scale_features.cpu().float().numpy()
        
        return features.squeeze(0)  # Remove batch dimension -> (4, 256)
    
    def forward(self, x):
        """
        Forward pass for compatibility with nn.Module.
        Note: This expects preprocessed tensors, not file paths.
        
        Args:
            x: Preprocessed image tensor (B, 3, H, W)
            
        Returns:
            Multi-scale feature tensor (B, num_scales, feature_dim)
            Default: (B, 4, 256)
        """
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            backbone_out = self.model.backbone.forward_image(x)
            
            # Get multi-scale features
            pyramid_features = backbone_out['backbone_fpn']
            
            # Pool each scale
            pooled_scales = []
            for feat in pyramid_features:
                pooled = feat.mean(dim=[-2, -1])
                pooled_scales.append(pooled)
            
            # Stack: (B, num_scales, feature_dim)
            multi_scale_features = torch.stack(pooled_scales, dim=1)
        
        return multi_scale_features.float()

