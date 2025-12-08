"""
DeepLabSyntheticModule - PyTorch Lightning Module for Synthetic Segmentation Training

Trains dual-head DeepLab on synthetic data with combined loss:
- Cross-Entropy loss for segmentation
- MSE loss for height prediction
- Combined: loss = CE + sqrt(MSE) (following paper's approach)

Paper's training configuration:
- Backbone: Xception-65
- Optimizer: Adam with lr=1e-5, weight_decay=4e-6
- Image size: 768×768
- Batch size: 44 (11 per GPU × 4 GPUs)
- Training: 20,000 iterations
- Multi-scale inference: [100%, 75%, 50%]
- Metrics: mIoU for segmentation, RMSE for height
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

try:
    from .DeepLabDualHead import DeepLabDualHead
except ImportError:
    from DeepLabDualHead import DeepLabDualHead


class DeepLabSyntheticModule(pl.LightningModule):
    """
    PyTorch Lightning module for training dual-head DeepLab on synthetic data.
    
    Predicts both segmentation masks and height maps.
    """
    
    def __init__(
        self,
        num_classes=4,  # background, grass, clover, weed
        lr=1e-5,  # Paper's learning rate for Xception-65
        weight_decay=4e-6,  # Paper's weight decay
        pretrained=True,
        backbone='xception65',  # 'resnet34' or 'xception65'
        output_stride=4,  # Paper uses 4 for Xception-65
        atrous_rates=[6, 12, 18],  # ASPP atrous rates
        multi_scale=[1.0, 0.75, 0.5],  # Multi-scale inference
        optimizer='Adam'  # 'Adam' or 'SGD'
    ):
        """
        Args:
            num_classes: Number of segmentation classes (default: 4)
            lr: Learning rate (default: 1e-5 from paper)
            weight_decay: Weight decay (default: 4e-6 from paper)
            pretrained: Use ImageNet pretrained encoder (default: True)
            backbone: Encoder architecture - 'resnet34' or 'xception65' (default: 'xception65')
            output_stride: Encoder output stride (default: 4)
            atrous_rates: ASPP atrous rates (default: [6, 12, 18])
            multi_scale: Multi-scale inference scales (default: [1.0, 0.75, 0.5])
            optimizer: Optimizer type - 'Adam' or 'SGD' (default: 'Adam')
        """
        super().__init__()
        
        # Save hyperparameters
        self.save_hyperparameters()
        
        # Create dual-head model
        print(f"Initializing DeepLabDualHead (backbone={backbone}, pretrained={pretrained})...")
        self.model = DeepLabDualHead(
            num_classes=num_classes,
            pretrained=pretrained,
            output_stride=output_stride,
            backbone=backbone,
            atrous_rates=atrous_rates
        )
        
        # Loss functions
        self.seg_criterion = nn.CrossEntropyLoss(ignore_index=255)
        self.height_criterion = nn.MSELoss()
        
        # Metrics storage
        self.validation_step_outputs = []
        
        print(f"DeepLabSyntheticModule initialized")
        print(f"  - Backbone: {backbone}")
        print(f"  - Num classes: {num_classes}")
        print(f"  - Learning rate: {lr}")
        print(f"  - Optimizer: {optimizer}")
        print(f"  - Weight decay: {weight_decay}")
        print(f"  - Output stride: {output_stride}")
        print(f"  - Atrous rates: {atrous_rates}")
        print(f"  - Multi-scale: {multi_scale}")
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            seg_logits: Segmentation logits (B, num_classes, H, W)
            height_map: Height predictions (B, 1, H, W)
        """
        return self.model(x)
    
    def compute_loss(self, seg_logits, height_map, seg_targets, height_targets):
        """
        Compute combined loss following paper's approach.
        
        Args:
            seg_logits: Predicted segmentation logits (B, num_classes, H, W)
            height_map: Predicted height (B, 1, H, W)
            seg_targets: Ground truth segmentation masks (B, H, W)
            height_targets: Ground truth height (B, H, W)
        
        Returns:
            total_loss: Combined loss
            seg_loss: Segmentation loss (for logging)
            height_loss: Height loss (for logging)
        """
        # Segmentation loss (cross-entropy)
        seg_loss = self.seg_criterion(seg_logits, seg_targets)
        
        # Height loss (MSE)
        # Squeeze height_map from (B, 1, H, W) to (B, H, W)
        height_map_squeezed = height_map.squeeze(1)
        height_mse = self.height_criterion(height_map_squeezed, height_targets)
        
        # Paper uses sqrt(MSE) for height loss
        height_loss = torch.sqrt(height_mse)
        
        # Combined loss
        total_loss = seg_loss + height_loss
        
        return total_loss, seg_loss, height_loss
    
    def training_step(self, batch, batch_idx):
        """Training step"""
        images, seg_masks, height_maps = batch
        
        # Forward pass
        seg_logits, pred_height = self(images)
        
        # Compute loss
        total_loss, seg_loss, height_loss = self.compute_loss(
            seg_logits, pred_height, seg_masks, height_maps
        )
        
        # Compute metrics
        with torch.no_grad():
            seg_preds = torch.argmax(seg_logits, dim=1)
            miou = self._compute_mean_iou(seg_preds, seg_masks)
        
        # Log metrics
        self.log('train_loss', total_loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log('train_seg_loss', seg_loss, on_step=False, on_epoch=True)
        self.log('train_height_loss', height_loss, on_step=False, on_epoch=True)
        self.log('train_miou', miou, prog_bar=True, on_step=False, on_epoch=True)
        
        return total_loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step"""
        images, seg_masks, height_maps = batch
        
        # Forward pass
        seg_logits, pred_height = self(images)
        
        # Compute loss
        total_loss, seg_loss, height_loss = self.compute_loss(
            seg_logits, pred_height, seg_masks, height_maps
        )
        
        # Get predictions
        seg_preds = torch.argmax(seg_logits, dim=1)
        
        # Store for epoch-end computation
        self.validation_step_outputs.append({
            'total_loss': total_loss.detach(),
            'seg_loss': seg_loss.detach(),
            'height_loss': height_loss.detach(),
            'seg_preds': seg_preds.detach(),
            'seg_masks': seg_masks.detach(),
            'pred_height': pred_height.detach(),
            'true_height': height_maps.detach()
        })
        
        return total_loss
    
    def on_validation_epoch_end(self):
        """Called at the end of validation epoch"""
        # Gather all predictions and targets
        all_total_losses = [x['total_loss'] for x in self.validation_step_outputs]
        all_seg_losses = [x['seg_loss'] for x in self.validation_step_outputs]
        all_height_losses = [x['height_loss'] for x in self.validation_step_outputs]
        all_seg_preds = torch.cat([x['seg_preds'] for x in self.validation_step_outputs])
        all_seg_masks = torch.cat([x['seg_masks'] for x in self.validation_step_outputs])
        all_pred_heights = torch.cat([x['pred_height'] for x in self.validation_step_outputs])
        all_true_heights = torch.cat([x['true_height'] for x in self.validation_step_outputs])
        
        # Compute metrics
        avg_total_loss = torch.stack(all_total_losses).mean()
        avg_seg_loss = torch.stack(all_seg_losses).mean()
        avg_height_loss = torch.stack(all_height_losses).mean()
        miou = self._compute_mean_iou(all_seg_preds, all_seg_masks)
        
        # Compute per-class IoU
        iou_per_class = self._compute_per_class_iou(all_seg_preds, all_seg_masks)
        
        # Compute height RMSE
        height_rmse = torch.sqrt(F.mse_loss(
            all_pred_heights.squeeze(1), all_true_heights
        ))
        
        # Log metrics
        self.log('val_loss', avg_total_loss, prog_bar=True, sync_dist=True)
        self.log('val_seg_loss', avg_seg_loss, sync_dist=True)
        self.log('val_height_loss', avg_height_loss, sync_dist=True)
        self.log('val_miou', miou, prog_bar=True, sync_dist=True)
        self.log('val_height_rmse', height_rmse, prog_bar=True, sync_dist=True)
        
        # Log per-class IoU
        class_names = ['background', 'grass', 'clover', 'weed']
        for class_id, class_iou in enumerate(iou_per_class):
            self.log(f'val_iou_{class_names[class_id]}', class_iou, sync_dist=True)
        
        # Clear stored outputs
        self.validation_step_outputs.clear()
    
    def _compute_mean_iou(self, preds, targets, num_classes=4):
        """
        Compute mean Intersection over Union (mIoU).
        
        Args:
            preds: Predicted masks (B, H, W)
            targets: Ground truth masks (B, H, W)
            num_classes: Number of classes (default: 4)
        
        Returns:
            Mean IoU across all classes
        """
        ious = []
        
        for class_id in range(num_classes):
            pred_mask = (preds == class_id)
            target_mask = (targets == class_id)
            
            intersection = (pred_mask & target_mask).sum().float()
            union = (pred_mask | target_mask).sum().float()
            
            if union > 0:
                iou = intersection / union
                ious.append(iou)
        
        if len(ious) > 0:
            return torch.stack(ious).mean()
        else:
            return torch.tensor(0.0, device=preds.device)
    
    def _compute_per_class_iou(self, preds, targets, num_classes=4):
        """Compute IoU for each class separately"""
        ious = []
        
        for class_id in range(num_classes):
            pred_mask = (preds == class_id)
            target_mask = (targets == class_id)
            
            intersection = (pred_mask & target_mask).sum().float()
            union = (pred_mask | target_mask).sum().float()
            
            if union > 0:
                iou = intersection / union
            else:
                iou = torch.tensor(0.0, device=preds.device)
            
            ious.append(iou)
        
        return ious
    
    def configure_optimizers(self):
        """Configure optimizer based on config"""
        # Ensure lr and weight_decay are floats (YAML can parse scientific notation as strings)
        lr = float(self.hparams.lr)
        weight_decay = float(self.hparams.weight_decay)
        
        if self.hparams.optimizer == 'Adam':
            optimizer = torch.optim.Adam(
                self.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif self.hparams.optimizer == 'SGD':
            # For backward compatibility with ResNet-34 config
            momentum = float(self.hparams.get('momentum', 0.9))
            optimizer = torch.optim.SGD(
                self.parameters(),
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                nesterov=False
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.hparams.optimizer}")
        
        # Learning rate scheduler - ReduceLROnPlateau for flexibility
        scheduler = {
            'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='max',
                factor=0.5,
                patience=5
            ),
            'monitor': 'val_miou',
            'interval': 'epoch',
            'frequency': 1
        }
        
        return [optimizer], [scheduler]
    
    def predict_step(self, batch, batch_idx):
        """Prediction step"""
        images, _, _ = batch
        seg_logits, height_map = self(images)
        seg_preds = torch.argmax(seg_logits, dim=1)
        seg_probs = F.softmax(seg_logits, dim=1)
        return seg_preds, height_map, seg_probs


# Test function
if __name__ == '__main__':
    print("Testing DeepLabSyntheticModule...")
    
    # Create module (using paper's Xception-65 config)
    model = DeepLabSyntheticModule(
        num_classes=4,
        lr=1e-5,
        weight_decay=4e-6,
        pretrained=False,  # Don't download weights for test
        backbone='xception65',
        output_stride=4,
        atrous_rates=[6, 12, 18],
        multi_scale=[1.0, 0.75, 0.5],
        optimizer='Adam'
    )
    
    # Test forward pass
    batch_size = 2
    img_size = 1024
    
    dummy_images = torch.randn(batch_size, 3, img_size, img_size)
    dummy_seg_masks = torch.randint(0, 4, (batch_size, img_size, img_size))
    dummy_height_maps = torch.rand(batch_size, img_size, img_size)
    
    print(f"\nInput:")
    print(f"  - Images: {dummy_images.shape}")
    print(f"  - Seg masks: {dummy_seg_masks.shape}")
    print(f"  - Height maps: {dummy_height_maps.shape}")
    
    # Forward pass
    seg_logits, height_preds = model(dummy_images)
    print(f"\nOutput:")
    print(f"  - Seg logits: {seg_logits.shape}")
    print(f"  - Height preds: {height_preds.shape}")
    
    # Test training step
    batch = (dummy_images, dummy_seg_masks, dummy_height_maps)
    loss = model.training_step(batch, 0)
    print(f"\nTraining loss: {loss.item():.4f}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel parameters:")
    print(f"  - Total: {total_params:,}")
    print(f"  - Trainable: {trainable_params:,}")
    
    print("\n✓ Test passed!")

