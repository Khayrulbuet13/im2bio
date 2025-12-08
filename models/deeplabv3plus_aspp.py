"""
DeepLabv3+ Atrous Spatial Pyramid Pooling (ASPP) Module

Based on the paper: "Robust Species Distribution Mapping of Crop Mixtures 
Using Color Images and Convolutional Neural Networks" (Sensors 2021)

ASPP aggregates multi-scale contextual information using atrous convolutions
with different dilation rates.

Configuration from paper:
- Atrous rates: [6, 12, 18]
- 5 parallel branches: 1×1 conv, 3×atrous convs, global pooling
- Concatenate all branches → 256 channels
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPPConv(nn.Module):
    """Atrous convolution with BatchNorm and ReLU"""
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, 3, 
            padding=dilation, dilation=dilation, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class ASPPPooling(nn.Module):
    """Global average pooling branch"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        size = x.shape[-2:]
        x = self.gap(x)
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        # Upsample to original size
        x = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
        return x


class DeepLabV3PlusASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling module for DeepLabv3+
    
    Aggregates features at multiple scales using parallel atrous convolutions.
    
    Architecture (from paper):
    - Branch 1: 1×1 convolution
    - Branch 2-4: 3×3 atrous convolution with rates [6, 12, 18]
    - Branch 5: Global average pooling → 1×1 conv → upsample
    - Concatenate all branches
    - 1×1 convolution → 256 channels
    """
    
    def __init__(self, in_channels=2048, out_channels=256, atrous_rates=[6, 12, 18]):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.atrous_rates = atrous_rates
        
        # Branch 1: 1×1 convolution
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Branches 2-4: Atrous convolutions
        self.aspp_convs = nn.ModuleList([
            ASPPConv(in_channels, out_channels, rate) 
            for rate in atrous_rates
        ])
        
        # Branch 5: Global average pooling
        self.global_pooling = ASPPPooling(in_channels, out_channels)
        
        # Concatenate all branches (5 branches × 256 channels = 1280)
        # Then project to output channels
        num_branches = len(atrous_rates) + 2  # 3 atrous + 1×1 + pooling = 5
        self.project = nn.Sequential(
            nn.Conv2d(num_branches * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)  # Dropout for regularization
        )
    
    def forward(self, x):
        """
        Forward pass through ASPP module.
        
        Args:
            x: High-level features from encoder (B, in_channels, H, W)
               Typically (B, 2048, H/16, W/16) from Xception-65
        
        Returns:
            Multi-scale features (B, out_channels, H, W)
            Typically (B, 256, H/16, W/16)
        """
        # Collect features from all branches
        features = []
        
        # Branch 1: 1×1 convolution
        features.append(self.conv1x1(x))
        
        # Branches 2-4: Atrous convolutions
        for aspp_conv in self.aspp_convs:
            features.append(aspp_conv(x))
        
        # Branch 5: Global pooling
        features.append(self.global_pooling(x))
        
        # Concatenate all features
        x = torch.cat(features, dim=1)
        
        # Project to output channels
        x = self.project(x)
        
        return x
    
    def get_output_channels(self):
        """Return number of output channels"""
        return self.out_channels


def create_deeplabv3plus_aspp(in_channels=2048, out_channels=256, atrous_rates=[6, 12, 18]):
    """
    Factory function to create ASPP module.
    
    Args:
        in_channels: Number of input channels from encoder
        out_channels: Number of output channels (default: 256)
        atrous_rates: List of dilation rates (default: [6, 12, 18] from paper)
    
    Returns:
        DeepLabV3PlusASPP instance
    """
    return DeepLabV3PlusASPP(
        in_channels=in_channels,
        out_channels=out_channels,
        atrous_rates=atrous_rates
    )


# Test function
if __name__ == '__main__':
    print("Testing DeepLabv3+ ASPP Module...")
    
    # Create ASPP module with paper's configuration
    aspp = DeepLabV3PlusASPP(
        in_channels=2048,
        out_channels=256,
        atrous_rates=[6, 12, 18]
    )
    
    # Test forward pass
    batch_size = 2
    h, w = 48, 48  # Typical size at stride 16 for 768×768 input
    dummy_input = torch.randn(batch_size, 2048, h, w)
    
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Expected: ({batch_size}, 2048, {h}, {w})")
    
    # Forward pass
    output = aspp(dummy_input)
    
    print(f"\nOutput shape: {output.shape}")
    print(f"Expected: ({batch_size}, 256, {h}, {w})")
    
    # Verify output channels
    assert output.shape[1] == 256, f"Expected 256 channels, got {output.shape[1]}"
    assert output.shape[2:] == dummy_input.shape[2:], "Spatial dimensions should be preserved"
    
    print(f"\nOutput channels: {aspp.get_output_channels()}")
    print(f"Atrous rates: {aspp.atrous_rates}")
    
    # Count parameters
    total_params = sum(p.numel() for p in aspp.parameters())
    print(f"\nTotal parameters: {total_params:,}")
    
    print("\n✓ Test passed!")


