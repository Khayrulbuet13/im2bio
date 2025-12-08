"""
ResNet-34 Encoder for DeepLabv3+

Standard ResNet-34 backbone modified to extract multi-level features:
- Low-level features: From layer1 (stride 4) for decoder skip connection
- High-level features: From layer4 (stride 16) for ASPP input

Based on torchvision ResNet implementation with modifications for segmentation.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNet34Encoder(nn.Module):
    """
    ResNet-34 encoder for semantic segmentation.
    
    Extracts multi-level features for DeepLabv3+ architecture.
    """
    
    def __init__(self, pretrained=True, output_stride=16):
        """
        Args:
            pretrained: Whether to use ImageNet pretrained weights
            output_stride: Output stride (8 or 16). Default: 16
        """
        super().__init__()
        
        self.output_stride = output_stride
        
        # Load pretrained ResNet-34
        resnet = models.resnet34(pretrained=pretrained)
        
        # Extract layers
        self.conv1 = resnet.conv1  # stride 2
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool  # stride 2 (total stride: 4)
        
        self.layer1 = resnet.layer1  # stride 1 (total stride: 4)  <- Low-level features
        self.layer2 = resnet.layer2  # stride 2 (total stride: 8)
        self.layer3 = resnet.layer3  # stride 2 (total stride: 16)
        self.layer4 = resnet.layer4  # stride 2 (total stride: 32) <- High-level features
        
        # For output_stride=16, we use dilated convolutions in layer4
        if output_stride == 16:
            # Keep layer3 at stride 2 (total stride 16)
            # Make layer4 dilated (dilation=2, stride=1) to keep stride at 16
            self._make_layer_dilated(self.layer4, dilation=2)
        elif output_stride == 8:
            # Make layer3 dilated (dilation=2)
            self._make_layer_dilated(self.layer3, dilation=2)
            # Make layer4 dilated (dilation=4)
            self._make_layer_dilated(self.layer4, dilation=4)
        
        # Channel dimensions
        self.low_level_channels = 64  # From layer1
        self.high_level_channels = 512  # From layer4 (ResNet-34 output)
    
    def _make_layer_dilated(self, layer, dilation):
        """
        Convert a layer to use dilated convolutions instead of strided convolutions.
        
        Args:
            layer: ResNet layer (nn.Sequential of BasicBlocks)
            dilation: Dilation rate
        """
        for module in layer.modules():
            if isinstance(module, nn.Conv2d):
                # Change stride to 1 and apply dilation
                if module.stride == (2, 2):
                    module.stride = (1, 1)
                if module.kernel_size == (3, 3):
                    module.dilation = (dilation, dilation)
                    module.padding = (dilation, dilation)
    
    def forward(self, x):
        """
        Forward pass through encoder.
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            low_level_feats: Low-level features (B, 64, H/4, W/4)
            high_level_feats: High-level features (B, 512, H/16, W/16)
        """
        # Initial convolution
        x = self.conv1(x)  # stride 2
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # stride 2 (total: 4)
        
        # ResNet blocks
        x = self.layer1(x)  # stride 1 (total: 4)
        low_level_feats = x  # Save for decoder skip connection
        
        x = self.layer2(x)  # stride 2 (total: 8)
        x = self.layer3(x)  # stride 2 (total: 16)
        x = self.layer4(x)  # stride 1 with dilation (total: 16)
        high_level_feats = x
        
        return low_level_feats, high_level_feats
    
    def get_channels(self):
        """
        Get channel dimensions for encoder outputs.
        
        Returns:
            Tuple of (low_level_channels, high_level_channels)
        """
        return self.low_level_channels, self.high_level_channels


# Test function
if __name__ == '__main__':
    print("Testing ResNet-34 Encoder...")
    
    # Create encoder
    encoder = ResNet34Encoder(pretrained=False, output_stride=16)
    
    # Test forward pass
    batch_size = 2
    img_size = 1024
    dummy_input = torch.randn(batch_size, 3, img_size, img_size)
    
    print(f"\nInput shape: {dummy_input.shape}")
    
    # Forward pass
    low_level, high_level = encoder(dummy_input)
    
    print(f"\nLow-level features: {low_level.shape}")
    print(f"Expected: ({batch_size}, 64, {img_size//4}, {img_size//4})")
    
    print(f"\nHigh-level features: {high_level.shape}")
    print(f"Expected: ({batch_size}, 512, {img_size//16}, {img_size//16})")
    
    # Verify shapes
    assert low_level.shape == (batch_size, 64, img_size//4, img_size//4), \
        f"Low-level features shape mismatch: {low_level.shape}"
    assert high_level.shape == (batch_size, 512, img_size//16, img_size//16), \
        f"High-level features shape mismatch: {high_level.shape}"
    
    # Get channel dimensions
    low_ch, high_ch = encoder.get_channels()
    print(f"\nChannel dimensions:")
    print(f"  Low-level: {low_ch}")
    print(f"  High-level: {high_ch}")
    
    # Count parameters
    total_params = sum(p.numel() for p in encoder.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\n✓ Test passed!")



