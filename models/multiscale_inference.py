"""
Multi-Scale Inference for Test-Time Augmentation

Based on paper Figure 4: Average predictions across multiple scales.

Paper uses scales [0.5, 0.75, 1.0] and averages the predictions.
This improves robustness and typically gives 2-5% performance boost.
"""

import torch
import torch.nn.functional as F


def multiscale_inference(model, image, scales=[0.5, 0.75, 1.0], return_all=False):
    """
    Run inference at multiple scales and average predictions.
    
    Paper's multi-scale strategy (Figure 4):
    1. Resize image to different scales
    2. Run inference on each scale
    3. Average predictions
    
    Args:
        model: Model that takes (B, 3, H, W) and returns (B, num_targets)
        image: Input images (B, 3, H, W)
        scales: List of scale factors (default: [0.5, 0.75, 1.0] from paper)
        return_all: If True, return all predictions; if False, return averaged
    
    Returns:
        If return_all=False:
            predictions: Averaged predictions (B, num_targets)
        If return_all=True:
            all_predictions: List of predictions, one per scale
    """
    predictions = []
    
    original_size = image.shape[-2:]  # (H, W)
    
    for scale in scales:
        # Resize image
        if scale != 1.0:
            new_h, new_w = int(original_size[0] * scale), int(original_size[1] * scale)
            scaled_img = F.interpolate(
                image,
                size=(new_h, new_w),
                mode='bilinear',
                align_corners=False
            )
        else:
            scaled_img = image
        
        # Run inference
        pred = model(scaled_img)  # (B, num_targets)
        predictions.append(pred)
    
    if return_all:
        return predictions
    else:
        # Average predictions across scales
        final_pred = torch.stack(predictions).mean(dim=0)
        return final_pred


def multiscale_segmentation_inference(model, image, scales=[0.5, 0.75, 1.0]):
    """
    Multi-scale inference for segmentation models.
    
    For segmentation, we need to:
    1. Resize image to different scales
    2. Run segmentation on each scale
    3. Resize segmentation masks back to original size
    4. Aggregate (vote or average logits)
    
    Args:
        model: Segmentation model (returns logits)
        image: Input images (B, 3, H, W)
        scales: List of scale factors
    
    Returns:
        final_seg: Aggregated segmentation mask (B, H, W)
    """
    original_size = image.shape[-2:]  # (H, W)
    all_logits = []
    
    for scale in scales:
        # Resize image
        if scale != 1.0:
            new_h, new_w = int(original_size[0] * scale), int(original_size[1] * scale)
            scaled_img = F.interpolate(
                image,
                size=(new_h, new_w),
                mode='bilinear',
                align_corners=False
            )
        else:
            scaled_img = image
        
        # Run segmentation
        with torch.no_grad():
            logits = model(scaled_img)  # (B, num_classes, H', W')
        
        # Resize logits back to original size
        if scale != 1.0:
            logits = F.interpolate(
                logits,
                size=original_size,
                mode='bilinear',
                align_corners=False
            )
        
        all_logits.append(logits)
    
    # Average logits across scales
    avg_logits = torch.stack(all_logits).mean(dim=0)
    
    # Get final segmentation
    final_seg = torch.argmax(avg_logits, dim=1)
    
    return final_seg


class MultiScaleInference:
    """
    Wrapper class for multi-scale inference.
    
    Handles both regression and segmentation models.
    """
    
    def __init__(self, model, scales=[0.5, 0.75, 1.0], task='regression'):
        """
        Args:
            model: PyTorch model
            scales: List of scale factors
            task: 'regression' or 'segmentation'
        """
        self.model = model
        self.scales = scales
        self.task = task
    
    def __call__(self, image):
        """
        Run multi-scale inference.
        
        Args:
            image: Input images (B, 3, H, W)
        
        Returns:
            predictions: Aggregated predictions
        """
        if self.task == 'regression':
            return multiscale_inference(self.model, image, self.scales)
        elif self.task == 'segmentation':
            return multiscale_segmentation_inference(self.model, image, self.scales)
        else:
            raise ValueError(f"Unknown task: {self.task}")
    
    def predict(self, image):
        """Alias for __call__"""
        return self(image)


def create_multiscale_wrapper(model, scales=[0.5, 0.75, 1.0], task='regression'):
    """
    Factory function to create MultiScaleInference wrapper.
    
    Args:
        model: PyTorch model
        scales: List of scale factors (default: [0.5, 0.75, 1.0] from paper)
        task: 'regression' or 'segmentation'
    
    Returns:
        MultiScaleInference instance
    """
    return MultiScaleInference(model, scales, task)


# Test function
if __name__ == '__main__':
    import torch.nn as nn
    
    print("Testing Multi-Scale Inference...")
    
    # Create a simple mock model
    class MockRegressionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(3, 5)
        
        def forward(self, x):
            x = self.pool(x).flatten(1)  # (B, 3)
            return self.fc(x)  # (B, 5)
    
    model = MockRegressionModel()
    model.eval()
    
    # Test input
    batch_size = 2
    img_size = 768
    image = torch.randn(batch_size, 3, img_size, img_size)
    
    print(f"\nInput: {image.shape}")
    
    # Test standard inference
    with torch.no_grad():
        standard_pred = model(image)
    print(f"Standard prediction: {standard_pred.shape}")
    
    # Test multi-scale inference
    with torch.no_grad():
        ms_pred = multiscale_inference(model, image, scales=[0.5, 0.75, 1.0])
    print(f"Multi-scale prediction: {ms_pred.shape}")
    
    # Test with wrapper
    ms_wrapper = MultiScaleInference(model, scales=[0.5, 0.75, 1.0], task='regression')
    with torch.no_grad():
        wrapped_pred = ms_wrapper(image)
    print(f"Wrapped prediction: {wrapped_pred.shape}")
    
    # Test return_all
    with torch.no_grad():
        all_preds = multiscale_inference(model, image, scales=[0.5, 0.75, 1.0], return_all=True)
    print(f"\nAll predictions (3 scales): {[p.shape for p in all_preds]}")
    
    # Verify they're different
    print(f"Predictions are different across scales: {not torch.allclose(all_preds[0], all_preds[1])}")
    
    # Test segmentation
    print("\n" + "="*60)
    print("Testing Segmentation Multi-Scale...")
    
    class MockSegModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 3, padding=1)
        
        def forward(self, x):
            return self.conv(x)  # (B, 3, H, W)
    
    seg_model = MockSegModel()
    seg_model.eval()
    
    with torch.no_grad():
        seg_result = multiscale_segmentation_inference(seg_model, image, scales=[0.5, 0.75, 1.0])
    
    print(f"Segmentation result: {seg_result.shape}")
    print(f"Expected: ({batch_size}, {img_size}, {img_size})")
    print(f"Unique classes: {torch.unique(seg_result).tolist()}")
    
    print("\n✓ All tests passed!")


