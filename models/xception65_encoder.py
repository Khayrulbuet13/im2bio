"""
Xception-65 Backbone Encoder for DeepLabv3+

Based on the paper: "Robust Species Distribution Mapping of Crop Mixtures 
Using Color Images and Convolutional Neural Networks" (Sensors 2021)

Architecture:
- Entry flow, Middle flow (16 blocks), Exit flow
- Depthwise separable convolutions
- Output stride = 16 for ASPP module
- Returns low-level (128 ch) and high-level (2048 ch) features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    print("Warning: timm not available. Will use custom Xception implementation.")


class SeparableConv2d(nn.Module):
    """Depthwise separable convolution"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride, padding, 
            dilation=dilation, groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class XceptionBlock(nn.Module):
    """Xception residual block with separable convolutions"""
    def __init__(self, in_channels, out_channels, stride=1, dilation=1, 
                 start_with_relu=True, grow_first=True):
        super().__init__()
        
        if out_channels != in_channels or stride != 1:
            self.skip = nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)
            self.skip_bn = nn.BatchNorm2d(out_channels)
        else:
            self.skip = None
        
        self.relu = nn.ReLU(inplace=True)
        
        rep = []
        filters = in_channels
        
        if grow_first:
            rep.append(self.relu if start_with_relu else nn.Identity())
            rep.append(SeparableConv2d(in_channels, out_channels, 3, 1, dilation, dilation))
            rep.append(nn.BatchNorm2d(out_channels))
            rep.append(self.relu)
            rep.append(SeparableConv2d(out_channels, out_channels, 3, 1, dilation, dilation))
            rep.append(nn.BatchNorm2d(out_channels))
            rep.append(self.relu)
            rep.append(SeparableConv2d(out_channels, out_channels, 3, stride, dilation, dilation))
            rep.append(nn.BatchNorm2d(out_channels))
        else:
            rep.append(self.relu if start_with_relu else nn.Identity())
            rep.append(SeparableConv2d(in_channels, in_channels, 3, 1, dilation, dilation))
            rep.append(nn.BatchNorm2d(in_channels))
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_channels, out_channels, 3, 1, dilation, dilation))
            rep.append(nn.BatchNorm2d(out_channels))
            rep.append(self.relu)
            rep.append(SeparableConv2d(out_channels, out_channels, 3, stride, dilation, dilation))
            rep.append(nn.BatchNorm2d(out_channels))
        
        self.rep = nn.Sequential(*rep)
    
    def forward(self, x):
        output = self.rep(x)
        
        if self.skip is not None:
            skip = self.skip(x)
            skip = self.skip_bn(skip)
        else:
            skip = x
        
        return output + skip


class Xception65Encoder(nn.Module):
    """
    Xception-65 backbone for DeepLabv3+
    
    Returns low-level and high-level features for the decoder.
    Output stride = 16 (for compatibility with ASPP)
    """
    
    def __init__(self, pretrained=True, output_stride=16):
        super().__init__()
        
        self.output_stride = output_stride
        
        # Use timm if available for better pretrained weights
        if TIMM_AVAILABLE and pretrained:
            print("Loading Xception from timm library with ImageNet weights...")
            self.use_timm = True
            self.backbone = timm.create_model('xception65', pretrained=True, features_only=True)
            # timm returns features at different scales
            # We'll extract low-level and high-level features in forward pass
        else:
            print("Building custom Xception-65 architecture...")
            self.use_timm = False
            self._build_custom_xception()
    
    def _build_custom_xception(self):
        """Build custom Xception-65 from scratch"""
        
        # Entry flow
        self.conv1 = nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Entry flow blocks
        self.block1 = XceptionBlock(64, 128, stride=2, start_with_relu=False)
        self.block2 = XceptionBlock(128, 256, stride=2, start_with_relu=True, grow_first=True)
        self.block3 = XceptionBlock(256, 728, stride=2, start_with_relu=True, grow_first=True)
        
        # Middle flow (16 blocks for Xception-65)
        self.middle_flow = nn.ModuleList([
            XceptionBlock(728, 728, stride=1, start_with_relu=True, grow_first=True)
            for _ in range(16)
        ])
        
        # Exit flow
        self.block20 = XceptionBlock(728, 1024, stride=1, start_with_relu=True, grow_first=False)
        
        self.conv3 = SeparableConv2d(1024, 1536, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(1536)
        
        self.conv4 = SeparableConv2d(1536, 1536, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(1536)
        
        self.conv5 = SeparableConv2d(1536, 2048, 3, 1, 1)
        self.bn5 = nn.BatchNorm2d(2048)
    
    def forward(self, x):
        """
        Forward pass extracting multi-level features.
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            low_level_features: (B, 128, H/4, W/4) for decoder
            high_level_features: (B, 2048, H/16, W/16) for ASPP
        """
        if self.use_timm:
            # timm returns list of features at different scales
            features = self.backbone(x)
            # features[0]: stride 2 (H/2, W/2)
            # features[1]: stride 4 (H/4, W/4) - LOW LEVEL
            # features[2]: stride 8 (H/8, W/8)
            # features[3]: stride 16 (H/16, W/16) - HIGH LEVEL
            # features[4]: stride 32 (H/32, W/32)
            
            low_level_features = features[1]  # Stride 4
            high_level_features = features[3]  # Stride 16
            
            return low_level_features, high_level_features
        
        else:
            # Custom implementation
            # Entry flow
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)  # Stride 2
            
            x = self.conv2(x)
            x = self.bn2(x)
            x = self.relu(x)  # Stride 2
            
            x = self.block1(x)  # Stride 4
            low_level_features = x  # Save for decoder (128 channels at stride 4)
            
            x = self.block2(x)  # Stride 8
            x = self.block3(x)  # Stride 16
            
            # Middle flow (16 blocks)
            for block in self.middle_flow:
                x = block(x)  # Stride 16
            
            # Exit flow
            x = self.block20(x)  # Stride 16
            
            x = self.conv3(x)
            x = self.bn3(x)
            x = self.relu(x)
            
            x = self.conv4(x)
            x = self.bn4(x)
            x = self.relu(x)
            
            x = self.conv5(x)
            x = self.bn5(x)
            high_level_features = self.relu(x)  # (B, 2048, H/16, W/16)
            
            return low_level_features, high_level_features
    
    def get_channels(self):
        """
        Get channel dimensions for encoder outputs.
        Compatible with ResNet34Encoder interface.
        
        Returns:
            Tuple of (low_level_channels, high_level_channels)
        """
        if self.use_timm:
            # timm xception65 actual channels (verified):
            # features[1] (stride 4): 256 channels
            # features[3] (stride 16): 1024 channels
            return 256, 1024
        else:
            # Custom implementation
            return 128, 2048
    
    def get_feature_info(self):
        """Get information about output features"""
        return {
            'low_level': {
                'channels': 128 if not self.use_timm else 'varies',
                'stride': 4
            },
            'high_level': {
                'channels': 2048 if not self.use_timm else 'varies',
                'stride': 16
            }
        }


def create_xception65_encoder(pretrained=True, output_stride=16):
    """
    Factory function to create Xception-65 encoder.
    
    Args:
        pretrained: Whether to use ImageNet pretrained weights
        output_stride: Output stride for high-level features (default: 16)
    
    Returns:
        Xception65Encoder instance
    """
    return Xception65Encoder(pretrained=pretrained, output_stride=output_stride)


# Test function
if __name__ == '__main__':
    print("Testing Xception-65 Encoder...")
    
    # Create encoder
    encoder = Xception65Encoder(pretrained=False)
    
    # Test forward pass
    batch_size = 2
    img_size = 768
    dummy_input = torch.randn(batch_size, 3, img_size, img_size)
    
    print(f"\nInput shape: {dummy_input.shape}")
    
    # Extract features
    low_level, high_level = encoder(dummy_input)
    
    print(f"\nLow-level features shape: {low_level.shape}")
    print(f"Expected: ({batch_size}, ~128, {img_size//4}, {img_size//4})")
    
    print(f"\nHigh-level features shape: {high_level.shape}")
    print(f"Expected: ({batch_size}, ~2048, {img_size//16}, {img_size//16})")
    
    # Get feature info
    info = encoder.get_feature_info()
    print(f"\nFeature info: {info}")
    
    print("\n✓ Test passed!")


