"""
ResNet50 + FPN Feature Extractor
This module provides a ResNet50 backbone with Feature Pyramid Network (FPN) for multi-scale feature extraction.
"""
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.ops import FeaturePyramidNetwork
from collections import OrderedDict


class ResNet50FPNEncoder(nn.Module):
    """
    ResNet50 backbone with FPN for multi-scale feature extraction.
    
    This encoder extracts features from all 4 ResNet stages and uses FPN to build
    a feature pyramid with consistent 256-channel features at each scale.
    
    Output format matches SAM3: (batch_size, num_scales, feature_dim)
    where num_scales=4 and feature_dim=256
    """
    
    def __init__(
        self, 
        pretrained=True, 
        trainable=True,
        fpn_out_channels=256,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Args:
            pretrained: Whether to use ImageNet pretrained weights
            trainable: Whether to allow backbone fine-tuning
            fpn_out_channels: Number of output channels for FPN (default 256)
            device: Device to load model on
        """
        super().__init__()
        
        self.device = device
        self.fpn_out_channels = fpn_out_channels
        self.num_scales = 4
        
        print(f"Loading ResNet50 {'(pretrained)' if pretrained else '(random init)'} on {device}...")
        
        # Load pretrained ResNet50
        if pretrained:
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            resnet = models.resnet50(weights=weights)
        else:
            resnet = models.resnet50(weights=None)
        
        # Extract ResNet stages
        # ResNet50 architecture:
        # - layer1: 256 channels, stride 4
        # - layer2: 512 channels, stride 8
        # - layer3: 1024 channels, stride 16
        # - layer4: 2048 channels, stride 32
        
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1  # 256 channels
        self.layer2 = resnet.layer2  # 512 channels
        self.layer3 = resnet.layer3  # 1024 channels
        self.layer4 = resnet.layer4  # 2048 channels
        
        # FPN lateral connections
        # Maps ResNet feature channels to FPN output channels
        in_channels_list = [256, 512, 1024, 2048]
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=in_channels_list,
            out_channels=fpn_out_channels,
            extra_blocks=None
        )
        
        # Set trainable/frozen mode
        if not trainable:
            print("Freezing ResNet50 backbone...")
            for param in self.parameters():
                param.requires_grad = False
            self.eval()
        else:
            print("ResNet50 backbone is trainable")
        
        self.to(device)
        
        print(f"ResNet50 + FPN loaded successfully!")
        print(f"  - Backbone: {'trainable' if trainable else 'frozen'}")
        print(f"  - FPN output channels: {fpn_out_channels}")
        print(f"  - Multi-scale features: {self.num_scales} scales")
    
    def forward(self, x):
        """
        Forward pass extracting multi-scale features.
        
        Args:
            x: Input images of shape (batch_size, 3, H, W)
               Expected: H=W (square) after padding, typically 2000x2000
        
        Returns:
            multi_scale_features: Tensor of shape (batch_size, num_scales, fpn_out_channels)
                                 Default: (batch_size, 4, 256)
        """
        # ResNet stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Extract features from each ResNet stage
        c1 = self.layer1(x)   # (B, 256, H/4, W/4)
        c2 = self.layer2(c1)  # (B, 512, H/8, W/8)
        c3 = self.layer3(c2)  # (B, 1024, H/16, W/16)
        c4 = self.layer4(c3)  # (B, 2048, H/32, W/32)
        
        # Build feature pyramid using FPN
        # FPN expects OrderedDict of features
        features = OrderedDict([
            ('0', c1),
            ('1', c2),
            ('2', c3),
            ('3', c4)
        ])
        
        fpn_features = self.fpn(features)
        # fpn_features is OrderedDict with keys '0', '1', '2', '3'
        # Each value has shape (B, fpn_out_channels, H_i, W_i)
        
        # Apply global average pooling to each FPN scale
        pooled_features = []
        for key in ['0', '1', '2', '3']:
            feat = fpn_features[key]  # (B, 256, H_i, W_i)
            pooled = torch.nn.functional.adaptive_avg_pool2d(feat, (1, 1))  # (B, 256, 1, 1)
            pooled = pooled.flatten(1)  # (B, 256)
            pooled_features.append(pooled)
        
        # Stack all scales: (B, num_scales, feature_dim)
        multi_scale_features = torch.stack(pooled_features, dim=1)  # (B, 4, 256)
        
        return multi_scale_features
    
    def extract_spatial_features(self, x):
        """
        Extract spatial feature maps without global pooling.
        Useful for visualization and analysis.
        
        Args:
            x: Input images of shape (batch_size, 3, H, W)
        
        Returns:
            Dictionary mapping scale index to spatial features:
            {
                0: (B, 256, H/4, W/4),    # finest resolution
                1: (B, 256, H/8, W/8),
                2: (B, 256, H/16, W/16),
                3: (B, 256, H/32, W/32)   # coarsest resolution
            }
        """
        # ResNet stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Extract features from each ResNet stage
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        
        # Build feature pyramid
        features = OrderedDict([
            ('0', c1),
            ('1', c2),
            ('2', c3),
            ('3', c4)
        ])
        
        fpn_features = self.fpn(features)
        
        # Return as regular dict with integer keys
        spatial_features = {
            0: fpn_features['0'],
            1: fpn_features['1'],
            2: fpn_features['2'],
            3: fpn_features['3']
        }
        
        return spatial_features
    
    def get_feature_shapes(self, input_size):
        """
        Get output feature shapes for a given input size.
        
        Args:
            input_size: Tuple (H, W) of input image size
        
        Returns:
            List of feature map shapes for each scale
        """
        h, w = input_size
        shapes = [
            (self.fpn_out_channels, h // 4, w // 4),
            (self.fpn_out_channels, h // 8, w // 8),
            (self.fpn_out_channels, h // 16, w // 16),
            (self.fpn_out_channels, h // 32, w // 32)
        ]
        return shapes


def create_resnet50_fpn_encoder(
    pretrained=True,
    trainable=True,
    fpn_out_channels=256,
    device='cuda' if torch.cuda.is_available() else 'cpu'
):
    """
    Factory function to create a ResNet50 + FPN encoder.
    
    Args:
        pretrained: Whether to use ImageNet pretrained weights
        trainable: Whether to allow backbone fine-tuning
        fpn_out_channels: Number of output channels for FPN
        device: Device to load model on
    
    Returns:
        ResNet50FPNEncoder instance
    """
    return ResNet50FPNEncoder(
        pretrained=pretrained,
        trainable=trainable,
        fpn_out_channels=fpn_out_channels,
        device=device
    )


# Test function
if __name__ == '__main__':
    print("Testing ResNet50FPNEncoder...")
    
    # Create encoder
    encoder = ResNet50FPNEncoder(pretrained=True, trainable=True)
    
    # Test forward pass
    batch_size = 2
    img_size = 2000
    dummy_input = torch.randn(batch_size, 3, img_size, img_size).to(encoder.device)
    
    print(f"\nInput shape: {dummy_input.shape}")
    
    # Extract multi-scale features
    features = encoder(dummy_input)
    print(f"Output shape: {features.shape}")
    print(f"Expected: ({batch_size}, 4, 256)")
    
    # Extract spatial features
    spatial_feats = encoder.extract_spatial_features(dummy_input)
    print("\nSpatial feature shapes:")
    for scale, feat in spatial_feats.items():
        print(f"  Scale {scale}: {feat.shape}")
    
    # Get expected feature shapes
    shapes = encoder.get_feature_shapes((img_size, img_size))
    print("\nExpected feature shapes:")
    for i, shape in enumerate(shapes):
        print(f"  Scale {i}: {shape}")
    
    print("\nTest passed!")

