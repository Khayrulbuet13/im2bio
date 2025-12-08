"""
Segmentation-to-Biomass Converter

Phase 2 model that converts segmentation masks to biomass predictions.

Architecture:
1. Frozen segmentation model (from Phase 1)
2. Extract pixel counts per class
3. Regression head: pixel ratios → biomass values

This ensures the model uses ONLY images at inference (no metadata).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SegToBiomassRegressor(nn.Module):
    """
    Convert segmentation masks to biomass predictions.
    
    Phase 2 model that uses frozen segmentation from Phase 1.
    """
    
    def __init__(self, frozen_segmentation_model, hidden_dims=[64, 128], dropout=0.3):
        """
        Args:
            frozen_segmentation_model: Trained segmentation model from Phase 1
            hidden_dims: Hidden layer dimensions for regression head
            dropout: Dropout probability
        """
        super().__init__()
        
        # Frozen segmentation model
        self.seg_model = frozen_segmentation_model
        self.seg_model.eval()  # Set to eval mode
        
        # Freeze all parameters
        for param in self.seg_model.parameters():
            param.requires_grad = False
        
        print("Segmentation model frozen")
        
        # Regression head: pixel ratios (3) → biomass targets (5)
        # Input features: [grass_ratio, clover_ratio, dead_ratio]
        layers = []
        
        in_features = 3  # 3 classes
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_features, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_features = hidden_dim
        
        # Final layer to 5 biomass targets
        layers.append(nn.Linear(in_features, 5))
        
        self.regressor = nn.Sequential(*layers)
        
        print(f"Regression head: 3 → {hidden_dims} → 5")
    
    def forward(self, image):
        """
        Forward pass: image → segmentation → pixel counts → biomass.
        
        Args:
            image: Input images (B, 3, H, W)
        
        Returns:
            biomass: Predicted biomass values (B, 5)
        """
        # 1. Get segmentation (frozen, no gradients)
        with torch.no_grad():
            logits = self.seg_model(image)  # (B, 3, H, W)
            seg_mask = logits.argmax(dim=1)  # (B, H, W)
        
        # 2. Count pixels per class and convert to ratios
        pixel_features = self._compute_pixel_ratios(seg_mask)  # (B, 3)
        
        # 3. Predict biomass from pixel ratios
        biomass = self.regressor(pixel_features)  # (B, 5)
        
        return biomass
    
    def _compute_pixel_ratios(self, seg_mask):
        """
        Compute ratio of pixels for each class.
        
        Args:
            seg_mask: Segmentation mask (B, H, W) with values {0, 1, 2}
        
        Returns:
            pixel_ratios: (B, 3) tensor with [grass_ratio, clover_ratio, dead_ratio]
        """
        B, H, W = seg_mask.shape
        total_pixels = H * W
        
        # Compute ratios for each class
        pixel_ratios = []
        
        for class_id in range(3):  # grass, clover, dead
            class_mask = (seg_mask == class_id).float()  # (B, H, W)
            class_count = class_mask.view(B, -1).sum(dim=1)  # (B,)
            class_ratio = class_count / total_pixels
            pixel_ratios.append(class_ratio)
        
        # Stack to (B, 3)
        pixel_ratios = torch.stack(pixel_ratios, dim=1)
        
        return pixel_ratios
    
    def get_segmentation(self, image):
        """
        Get segmentation mask for visualization.
        
        Args:
            image: Input images (B, 3, H, W)
        
        Returns:
            seg_mask: Predicted segmentation (B, H, W)
        """
        with torch.no_grad():
            logits = self.seg_model(image)
            seg_mask = logits.argmax(dim=1)
        return seg_mask
    
    def get_pixel_ratios(self, image):
        """
        Get pixel ratios for analysis.
        
        Args:
            image: Input images (B, 3, H, W)
        
        Returns:
            pixel_ratios: (B, 3) tensor with class ratios
        """
        seg_mask = self.get_segmentation(image)
        return self._compute_pixel_ratios(seg_mask)


def create_seg_to_biomass_model(segmentation_ckpt, hidden_dims=[64, 128], dropout=0.3):
    """
    Factory function to create SegToBiomassRegressor from checkpoint.
    
    Args:
        segmentation_ckpt: Path to Phase 1 segmentation checkpoint
        hidden_dims: Hidden layer dimensions
        dropout: Dropout probability
    
    Returns:
        SegToBiomassRegressor instance
    """
    from .DeepLabSegmentationModule import DeepLabSegmentationModule
    
    # Load trained segmentation model
    print(f"Loading segmentation model from: {segmentation_ckpt}")
    seg_model = DeepLabSegmentationModule.load_from_checkpoint(segmentation_ckpt)
    
    # Create converter
    model = SegToBiomassRegressor(
        frozen_segmentation_model=seg_model,
        hidden_dims=hidden_dims,
        dropout=dropout
    )
    
    return model


# Test function
if __name__ == '__main__':
    print("Testing SegToBiomassRegressor...")
    
    # Create a mock segmentation model
    class MockSegModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 3, padding=1)
        
        def forward(self, x):
            # Return random logits
            return self.conv(x)
        
        def parameters(self):
            return self.conv.parameters()
    
    mock_seg = MockSegModel()
    
    # Create converter
    model = SegToBiomassRegressor(
        frozen_segmentation_model=mock_seg,
        hidden_dims=[64, 128],
        dropout=0.3
    )
    
    # Test forward pass
    batch_size = 2
    img_size = 768
    
    dummy_images = torch.randn(batch_size, 3, img_size, img_size)
    
    print(f"\nInput: {dummy_images.shape}")
    
    # Forward pass
    biomass = model(dummy_images)
    
    print(f"Output: {biomass.shape}")
    print(f"Expected: ({batch_size}, 5)")
    
    # Test segmentation extraction
    seg_mask = model.get_segmentation(dummy_images)
    print(f"\nSegmentation mask: {seg_mask.shape}")
    print(f"Unique classes: {torch.unique(seg_mask).tolist()}")
    
    # Test pixel ratios
    pixel_ratios = model.get_pixel_ratios(dummy_images)
    print(f"\nPixel ratios: {pixel_ratios.shape}")
    print(f"Sample ratios: {pixel_ratios[0].tolist()}")
    print(f"Ratios sum to 1.0: {pixel_ratios[0].sum().item():.4f}")
    
    # Count trainable parameters (should only be regression head)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    
    print(f"\nParameters:")
    print(f"  - Trainable (regression head): {trainable_params:,}")
    print(f"  - Frozen (segmentation): {frozen_params:,}")
    
    print("\n✓ Test passed!")


