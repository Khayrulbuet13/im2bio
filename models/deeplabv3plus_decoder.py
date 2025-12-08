"""
DeepLabv3+ Decoder for Semantic Segmentation

Based on the paper: "Robust Species Distribution Mapping of Crop Mixtures 
Using Color Images and Convolutional Neural Networks" (Sensors 2021)

Decoder Architecture (CORRECTED):
1. Upsample high-level features 4× (stride 16 → 4)
2. Process low-level features with 1×1 conv → 48 channels
3. Concatenate upsampled + low-level features
4. Two 3×3 convs → 256 channels
5. ✅ Upsample 4× AGAIN (stride 4 → 1) to full resolution
6. Final 1×1 conv → num_classes

Output: (B, num_classes, H, W) full resolution segmentation logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepLabV3PlusDecoder(nn.Module):
    """
    DeepLabv3+ Decoder for semantic segmentation.
    
    Combines low-level and high-level features to produce
    full-resolution segmentation maps.
    """
    
    def __init__(self, num_classes=3, low_level_channels=128, 
                 high_level_channels=256, decoder_channels=256):
        """
        Args:
            num_classes: Number of segmentation classes (default: 3 for grass/clover/dead)
            low_level_channels: Channels from encoder low-level features
            high_level_channels: Channels from ASPP output (default: 256)
            decoder_channels: Channels in decoder conv layers (default: 256)
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.low_level_channels = low_level_channels
        self.high_level_channels = high_level_channels
        self.decoder_channels = decoder_channels
        
        # Process low-level features
        # Reduce channels from low_level_channels to 48
        self.conv_low = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        
        # Decoder convolutions after concatenation
        # Input: high_level_channels + 48 (e.g., 256 + 48 = 304)
        # Output: decoder_channels (256)
        self.conv1 = nn.Sequential(
            nn.Conv2d(high_level_channels + 48, decoder_channels, 3, 
                     padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.ReLU(inplace=True)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, 3, 
                     padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.ReLU(inplace=True)
        )
        
        # Final classification layer
        self.classifier = nn.Conv2d(decoder_channels, num_classes, 1)
    
    def forward(self, high_level_feats, low_level_feats):
        """
        Forward pass through decoder.
        
        Args:
            high_level_feats: Features from ASPP (B, high_level_channels, H/16, W/16)
            low_level_feats: Low-level features from encoder (B, low_level_channels, H/4, W/4)
        
        Returns:
            logits: Segmentation logits (B, num_classes, H, W) at FULL resolution
        """
        # Get target size from low-level features (stride 4)
        low_level_size = low_level_feats.shape[-2:]
        
        # 1. Upsample high-level features 4× (stride 16 → 4)
        x = F.interpolate(high_level_feats, size=low_level_size, 
                         mode='bilinear', align_corners=False)
        
        # 2. Process low-level features: reduce channels to 48
        low = self.conv_low(low_level_feats)
        
        # 3. Concatenate upsampled high-level + processed low-level
        x = torch.cat([x, low], dim=1)  # (B, 256+48, H/4, W/4)
        
        # 4. Refine with 3×3 convolutions
        x = self.conv1(x)  # (B, 256, H/4, W/4)
        x = self.conv2(x)  # (B, 256, H/4, W/4)
        
        # 5. ✅ CRITICAL: Upsample 4× AGAIN (stride 4 → 1) to full resolution
        # This was the missing step in the original plan!
        full_size = (low_level_size[0] * 4, low_level_size[1] * 4)
        x = F.interpolate(x, size=full_size, mode='bilinear', align_corners=False)
        
        # 6. Final classification
        logits = self.classifier(x)  # (B, num_classes, H, W)
        
        return logits


class DeepLabV3Plus(nn.Module):
    """
    Complete DeepLabv3+ model combining Encoder + ASPP + Decoder.
    
    This is the full segmentation model for Phase 1.
    """
    
    def __init__(self, encoder, aspp, decoder):
        """
        Args:
            encoder: Xception65Encoder instance
            aspp: DeepLabV3PlusASPP instance
            decoder: DeepLabV3PlusDecoder instance
        """
        super().__init__()
        
        self.encoder = encoder
        self.aspp = aspp
        self.decoder = decoder
    
    def forward(self, x):
        """
        Forward pass through full model.
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            logits: Segmentation logits (B, num_classes, H, W)
        """
        # Extract multi-level features from encoder
        low_level_feats, high_level_feats = self.encoder(x)
        
        # Apply ASPP to high-level features
        high_level_feats = self.aspp(high_level_feats)
        
        # Decode to full resolution
        logits = self.decoder(high_level_feats, low_level_feats)
        
        return logits
    
    def predict(self, x):
        """
        Predict segmentation masks (argmax of logits).
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            masks: Predicted class for each pixel (B, H, W)
        """
        logits = self.forward(x)
        masks = torch.argmax(logits, dim=1)
        return masks


def create_deeplabv3plus_model(num_classes=3, encoder=None, aspp=None, 
                                low_level_channels=128, pretrained=True):
    """
    Factory function to create complete DeepLabv3+ model.
    
    Args:
        num_classes: Number of segmentation classes (default: 3)
        encoder: Optional custom encoder (if None, creates Xception65)
        aspp: Optional custom ASPP (if None, creates default ASPP)
        low_level_channels: Channels from encoder low-level features
        pretrained: Whether to use pretrained encoder weights
    
    Returns:
        DeepLabV3Plus model instance
    """
    # Create encoder if not provided
    if encoder is None:
        from .xception65_encoder import Xception65Encoder
        encoder = Xception65Encoder(pretrained=pretrained)
    
    # Create ASPP if not provided
    if aspp is None:
        from .deeplabv3plus_aspp import DeepLabV3PlusASPP
        aspp = DeepLabV3PlusASPP(
            in_channels=2048,  # Xception65 output
            out_channels=256,
            atrous_rates=[6, 12, 18]
        )
    
    # Create decoder
    decoder = DeepLabV3PlusDecoder(
        num_classes=num_classes,
        low_level_channels=low_level_channels,
        high_level_channels=256,  # ASPP output
        decoder_channels=256
    )
    
    # Combine into full model
    model = DeepLabV3Plus(encoder, aspp, decoder)
    
    return model


# Test function
if __name__ == '__main__':
    print("Testing DeepLabv3+ Decoder...")
    
    # Test decoder standalone
    decoder = DeepLabV3PlusDecoder(
        num_classes=3,
        low_level_channels=128,
        high_level_channels=256,
        decoder_channels=256
    )
    
    batch_size = 2
    img_size = 768
    
    # Simulate encoder outputs
    low_level = torch.randn(batch_size, 128, img_size // 4, img_size // 4)
    high_level = torch.randn(batch_size, 256, img_size // 16, img_size // 16)
    
    print(f"\nLow-level input: {low_level.shape}")
    print(f"High-level input: {high_level.shape}")
    
    # Forward pass
    logits = decoder(high_level, low_level)
    
    print(f"\nOutput logits: {logits.shape}")
    print(f"Expected: ({batch_size}, 3, {img_size}, {img_size})")
    
    # Verify full resolution
    assert logits.shape == (batch_size, 3, img_size, img_size), \
        f"Expected full resolution output, got {logits.shape}"
    
    print("\n✓ Decoder test passed!")
    
    # Test full model
    print("\n" + "="*60)
    print("Testing Full DeepLabv3+ Model...")
    print("="*60)
    
    try:
        model = create_deeplabv3plus_model(num_classes=3, pretrained=False)
        
        dummy_input = torch.randn(batch_size, 3, img_size, img_size)
        print(f"\nInput: {dummy_input.shape}")
        
        output = model(dummy_input)
        print(f"Output: {output.shape}")
        print(f"Expected: ({batch_size}, 3, {img_size}, {img_size})")
        
        # Test prediction
        masks = model.predict(dummy_input)
        print(f"\nPredicted masks: {masks.shape}")
        print(f"Unique classes: {torch.unique(masks).tolist()}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\nTotal parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
        print("\n✓ Full model test passed!")
        
    except Exception as e:
        print(f"\n✗ Full model test failed: {e}")
        print("Note: This may fail if timm is not installed or if running without dependencies.")


