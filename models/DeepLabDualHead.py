"""
Dual-Head DeepLabv3+ for Segmentation and Height Prediction

Architecture from paper:
- Shared encoder (ResNet-34 or Xception-65)
- Shared ASPP module
- Two separate decoder heads:
  1. Segmentation decoder: 4 classes (background, grass, clover, weed)
  2. Height decoder: 1 channel (continuous height/density map)

This dual-task learning helps the model learn better representations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .resnet34_encoder import ResNet34Encoder
    from .xception65_encoder import Xception65Encoder
    from .deeplabv3plus_aspp import DeepLabV3PlusASPP
    from .deeplabv3plus_decoder import DeepLabV3PlusDecoder
except ImportError:
    # Fallback for running as script
    from resnet34_encoder import ResNet34Encoder
    from xception65_encoder import Xception65Encoder
    from deeplabv3plus_aspp import DeepLabV3PlusASPP
    from deeplabv3plus_decoder import DeepLabV3PlusDecoder


class DeepLabDualHead(nn.Module):
    """
    Dual-head DeepLabv3+ for joint segmentation and height prediction.
    
    Architecture:
    - Encoder: ResNet-34 or Xception-65 (shared)
    - ASPP: Multi-scale feature aggregation (shared)
    - Decoder 1: Segmentation (4 classes)
    - Decoder 2: Height prediction (1 channel)
    """
    
    def __init__(
        self,
        num_classes=4,  # background, grass, clover, weed
        pretrained=True,
        output_stride=16,
        backbone='resnet34',  # 'resnet34' or 'xception65'
        atrous_rates=[6, 12, 18]  # ASPP atrous rates
    ):
        """
        Args:
            num_classes: Number of segmentation classes (default: 4)
            pretrained: Use ImageNet pretrained encoder (default: True)
            output_stride: Encoder output stride (default: 16)
            backbone: Encoder architecture - 'resnet34' or 'xception65' (default: 'resnet34')
            atrous_rates: ASPP atrous rates (default: [6, 12, 18])
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.output_stride = output_stride
        self.backbone = backbone
        
        # Shared encoder - select based on backbone
        if backbone == 'xception65':
            print(f"Creating Xception-65 encoder (pretrained={pretrained})...")
            self.encoder = Xception65Encoder(
                pretrained=pretrained,
                output_stride=output_stride
            )
        elif backbone == 'resnet34':
            print(f"Creating ResNet-34 encoder (pretrained={pretrained})...")
            self.encoder = ResNet34Encoder(
                pretrained=pretrained,
                output_stride=output_stride
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}. Use 'resnet34' or 'xception65'")
        
        low_ch, high_ch = self.encoder.get_channels()
        print(f"Encoder channels: low={low_ch}, high={high_ch}")
        
        # Shared ASPP module
        print(f"Creating ASPP module (atrous_rates={atrous_rates})...")
        self.aspp = DeepLabV3PlusASPP(
            in_channels=high_ch,  # 512 for ResNet-34, 2048 for Xception-65
            out_channels=256,
            atrous_rates=atrous_rates
        )
        
        # Decoder 1: Segmentation head
        print(f"Creating segmentation decoder ({num_classes} classes)...")
        self.seg_decoder = DeepLabV3PlusDecoder(
            num_classes=num_classes,
            low_level_channels=low_ch,  # 64 for ResNet-34, 128 for Xception-65
            high_level_channels=256,  # ASPP output
            decoder_channels=256
        )
        
        # Decoder 2: Height head
        print(f"Creating height decoder...")
        self.height_decoder = DeepLabV3PlusDecoder(
            num_classes=1,  # Single channel for height
            low_level_channels=low_ch,  # 64 for ResNet-34, 128 for Xception-65
            high_level_channels=256,
            decoder_channels=256
        )
        
        print(f"DeepLabDualHead created successfully!")
    
    def forward(self, x):
        """
        Forward pass through dual-head model.
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            seg_logits: Segmentation logits (B, num_classes, H, W)
            height_map: Height predictions (B, 1, H, W)
        """
        input_size = x.shape[-2:]
        
        # Extract multi-level features
        low_level_feats, high_level_feats = self.encoder(x)
        
        # Apply ASPP to high-level features
        aspp_feats = self.aspp(high_level_feats)
        
        # Decode for segmentation
        seg_logits = self.seg_decoder(aspp_feats, low_level_feats)
        
        # Decode for height (reuse ASPP features)
        height_map = self.height_decoder(aspp_feats, low_level_feats)
        
        # Ensure output matches input size
        if seg_logits.shape[-2:] != input_size:
            seg_logits = F.interpolate(
                seg_logits, size=input_size, 
                mode='bilinear', align_corners=False
            )
        
        if height_map.shape[-2:] != input_size:
            height_map = F.interpolate(
                height_map, size=input_size,
                mode='bilinear', align_corners=False
            )
        
        return seg_logits, height_map
    
    def predict_segmentation(self, x):
        """
        Predict segmentation masks (argmax of logits).
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            masks: Predicted class for each pixel (B, H, W)
        """
        seg_logits, _ = self.forward(x)
        masks = torch.argmax(seg_logits, dim=1)
        return masks
    
    def predict_all(self, x):
        """
        Predict both segmentation and height.
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            seg_masks: Segmentation masks (B, H, W)
            height_map: Height predictions (B, 1, H, W)
            seg_probs: Segmentation probabilities (B, num_classes, H, W)
        """
        seg_logits, height_map = self.forward(x)
        seg_masks = torch.argmax(seg_logits, dim=1)
        seg_probs = F.softmax(seg_logits, dim=1)
        return seg_masks, height_map, seg_probs


def create_deeplab_dualhead(num_classes=4, pretrained=True, output_stride=16, 
                           backbone='resnet34', atrous_rates=[6, 12, 18]):
    """
    Factory function to create dual-head DeepLabv3+ model.
    
    Args:
        num_classes: Number of segmentation classes (default: 4)
        pretrained: Use ImageNet pretrained weights (default: True)
        output_stride: Encoder output stride (default: 16)
        backbone: Encoder architecture - 'resnet34' or 'xception65' (default: 'resnet34')
        atrous_rates: ASPP atrous rates (default: [6, 12, 18])
    
    Returns:
        DeepLabDualHead model instance
    """
    return DeepLabDualHead(
        num_classes=num_classes,
        pretrained=pretrained,
        output_stride=output_stride,
        backbone=backbone,
        atrous_rates=atrous_rates
    )


# Test function
if __name__ == '__main__':
    print("Testing DeepLabDualHead Model...")
    print("="*60)
    
    # Create model
    model = create_deeplab_dualhead(
        num_classes=4,
        pretrained=False,  # Don't download weights for test
        output_stride=16
    )
    
    print("\n" + "="*60)
    print("Testing forward pass...")
    print("="*60)
    
    # Test forward pass
    batch_size = 2
    img_size = 1024
    dummy_input = torch.randn(batch_size, 3, img_size, img_size)
    
    print(f"\nInput shape: {dummy_input.shape}")
    
    # Forward pass
    seg_logits, height_map = model(dummy_input)
    
    print(f"\nOutputs:")
    print(f"  Segmentation logits: {seg_logits.shape}")
    print(f"  Expected: ({batch_size}, 4, {img_size}, {img_size})")
    print(f"  Height map: {height_map.shape}")
    print(f"  Expected: ({batch_size}, 1, {img_size}, {img_size})")
    
    # Verify shapes
    assert seg_logits.shape == (batch_size, 4, img_size, img_size), \
        f"Segmentation shape mismatch: {seg_logits.shape}"
    assert height_map.shape == (batch_size, 1, img_size, img_size), \
        f"Height shape mismatch: {height_map.shape}"
    
    # Test prediction methods
    print("\n" + "="*60)
    print("Testing prediction methods...")
    print("="*60)
    
    seg_masks = model.predict_segmentation(dummy_input)
    print(f"\nSegmentation masks: {seg_masks.shape}")
    print(f"Unique classes: {torch.unique(seg_masks).tolist()}")
    
    seg_masks_full, height_full, seg_probs = model.predict_all(dummy_input)
    print(f"\nFull prediction:")
    print(f"  Seg masks: {seg_masks_full.shape}")
    print(f"  Height: {height_full.shape}")
    print(f"  Seg probs: {seg_probs.shape}")
    print(f"  Prob sum (should be ~1.0): {seg_probs.sum(dim=1).mean():.4f}")
    
    # Count parameters
    print("\n" + "="*60)
    print("Model statistics...")
    print("="*60)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    aspp_params = sum(p.numel() for p in model.aspp.parameters())
    seg_decoder_params = sum(p.numel() for p in model.seg_decoder.parameters())
    height_decoder_params = sum(p.numel() for p in model.height_decoder.parameters())
    
    print(f"\nParameter breakdown:")
    print(f"  Encoder: {encoder_params:,}")
    print(f"  ASPP: {aspp_params:,}")
    print(f"  Seg decoder: {seg_decoder_params:,}")
    print(f"  Height decoder: {height_decoder_params:,}")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    print("\n" + "="*60)
    print("✓ All tests passed!")
    print("="*60)

