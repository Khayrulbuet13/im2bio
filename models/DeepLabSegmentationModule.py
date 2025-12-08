"""
DeepLabSegmentationModule - PyTorch Lightning Module for Phase 1 Segmentation

Trains DeepLabv3+ for semantic segmentation of grass/clover/dead.

This is Phase 1 of the two-phase approach:
- Phase 1: Learn to segment vegetation types (this module)
- Phase 2: Convert segmentation to biomass predictions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from .xception65_encoder import Xception65Encoder
from .deeplabv3plus_aspp import DeepLabV3PlusASPP
from .deeplabv3plus_decoder import DeepLabV3PlusDecoder, DeepLabV3Plus


class DeepLabSegmentationModule(pl.LightningModule):
    """
    PyTorch Lightning module for semantic segmentation training.
    
    Architecture: Xception-65 + DeepLabv3+ ASPP + Decoder
    Loss: Weighted Cross-Entropy
    Metrics: IoU (Intersection over Union)
    """
    
    def __init__(
        self,
        num_classes=3,
        lr=1e-5,  # Paper's learning rate
        weight_decay=4e-6,  # Paper's weight decay
        class_weights=None,  # Optional class weights for imbalanced data
        encoder_pretrained=True,
        low_level_channels=None,  # Auto-detected from encoder
    ):
        """
        Args:
            num_classes: Number of segmentation classes (default: 3 for grass/clover/dead)
            lr: Learning rate (default: 1e-5 from paper)
            weight_decay: Weight decay (default: 4e-6 from paper)
            class_weights: Optional tensor of class weights for loss
            encoder_pretrained: Whether to use ImageNet pretrained weights
            low_level_channels: Channels from encoder (auto-detected if None)
        """
        super().__init__()
        
        # Save hyperparameters
        self.save_hyperparameters()
        
        # Create encoder
        print(f"Initializing Xception-65 encoder (pretrained={encoder_pretrained})...")
        self.encoder = Xception65Encoder(pretrained=encoder_pretrained, output_stride=16)
        
        # Detect low-level channels from encoder
        if low_level_channels is None:
            # Test forward pass to get channel dimensions
            with torch.no_grad():
                dummy = torch.randn(1, 3, 768, 768)
                try:
                    low_feat, high_feat = self.encoder(dummy)
                    low_level_channels = low_feat.shape[1]
                    high_level_channels = high_feat.shape[1]
                    print(f"Auto-detected channels: low={low_level_channels}, high={high_level_channels}")
                except Exception as e:
                    print(f"Warning: Could not auto-detect channels: {e}")
                    low_level_channels = 128  # Default for Xception-65
                    high_level_channels = 2048
        else:
            high_level_channels = 2048
        
        # Create ASPP
        print(f"Initializing ASPP module...")
        self.aspp = DeepLabV3PlusASPP(
            in_channels=high_level_channels,
            out_channels=256,
            atrous_rates=[6, 12, 18]  # Paper's rates
        )
        
        # Create decoder
        print(f"Initializing decoder...")
        self.decoder = DeepLabV3PlusDecoder(
            num_classes=num_classes,
            low_level_channels=low_level_channels,
            high_level_channels=256,  # ASPP output
            decoder_channels=256
        )
        
        # Loss function
        if class_weights is not None:
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        else:
            # Default weights from paper (adjusted for grass/clover/dead)
            # grass: 1.46, clover: 3.97, dead: 2.86
            class_weights = torch.tensor([1.46, 3.97, 2.86], dtype=torch.float32)
        
        self.criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)
        
        # Metrics storage
        self.validation_step_outputs = []
        
        print(f"DeepLabSegmentationModule initialized")
        print(f"  - Num classes: {num_classes}")
        print(f"  - Learning rate: {lr}")
        print(f"  - Weight decay: {weight_decay}")
        print(f"  - Class weights: {class_weights.tolist()}")
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            logits: Segmentation logits (B, num_classes, H, W)
        """
        # Extract features
        low_level_feats, high_level_feats = self.encoder(x)
        
        # Apply ASPP
        high_level_feats = self.aspp(high_level_feats)
        
        # Decode
        logits = self.decoder(high_level_feats, low_level_feats)
        
        return logits
    
    def training_step(self, batch, batch_idx):
        """Training step"""
        images, masks = batch
        
        # Forward pass
        logits = self(images)
        
        # Compute loss
        loss = self.criterion(logits, masks)
        
        # Compute IoU for logging
        with torch.no_grad():
            preds = torch.argmax(logits, dim=1)
            iou = self._compute_mean_iou(preds, masks)
        
        # Log metrics
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log('train_iou', iou, prog_bar=True, on_step=False, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step"""
        images, masks = batch
        
        # Forward pass
        logits = self(images)
        
        # Compute loss
        loss = self.criterion(logits, masks)
        
        # Get predictions
        preds = torch.argmax(logits, dim=1)
        
        # Store for epoch-end computation
        self.validation_step_outputs.append({
            'loss': loss.detach(),
            'preds': preds.detach(),
            'masks': masks.detach()
        })
        
        return loss
    
    def on_validation_epoch_end(self):
        """Called at the end of validation epoch"""
        # Gather all predictions and masks
        all_losses = [x['loss'] for x in self.validation_step_outputs]
        all_preds = torch.cat([x['preds'] for x in self.validation_step_outputs])
        all_masks = torch.cat([x['masks'] for x in self.validation_step_outputs])
        
        # Compute metrics
        avg_loss = torch.stack(all_losses).mean()
        iou = self._compute_mean_iou(all_preds, all_masks)
        
        # Compute per-class IoU
        iou_per_class = self._compute_per_class_iou(all_preds, all_masks)
        
        # Log metrics
        self.log('val_loss', avg_loss, prog_bar=True, sync_dist=True)
        self.log('val_iou', iou, prog_bar=True, sync_dist=True)
        
        for class_id, class_iou in enumerate(iou_per_class):
            class_name = ['grass', 'clover', 'dead'][class_id]
            self.log(f'val_iou_{class_name}', class_iou, prog_bar=False, sync_dist=True)
        
        # Clear stored outputs
        self.validation_step_outputs.clear()
    
    def _compute_mean_iou(self, preds, targets, num_classes=3):
        """
        Compute mean Intersection over Union (mIoU).
        
        Args:
            preds: Predicted masks (B, H, W)
            targets: Ground truth masks (B, H, W)
            num_classes: Number of classes
        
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
    
    def _compute_per_class_iou(self, preds, targets, num_classes=3):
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
        """Configure optimizer (Adam with paper's parameters)"""
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
            betas=(0.9, 0.999),  # Adam defaults
            eps=1e-8
        )
        
        # Paper uses constant learning rate (no scheduler mentioned)
        # But we can optionally use ReduceLROnPlateau for better convergence
        scheduler = {
            'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='max',
                factor=0.5,
                patience=5,
                verbose=True
            ),
            'monitor': 'val_iou',
            'interval': 'epoch',
            'frequency': 1
        }
        
        return [optimizer], [scheduler]
    
    def predict_step(self, batch, batch_idx):
        """Prediction step"""
        images, _ = batch
        logits = self(images)
        preds = torch.argmax(logits, dim=1)
        return preds


# Test function
if __name__ == '__main__':
    print("Testing DeepLabSegmentationModule...")
    
    # Create module
    model = DeepLabSegmentationModule(
        num_classes=3,
        lr=1e-5,
        weight_decay=4e-6,
        encoder_pretrained=False  # Don't download weights for test
    )
    
    # Test forward pass
    batch_size = 2
    img_size = 768
    
    dummy_images = torch.randn(batch_size, 3, img_size, img_size)
    dummy_masks = torch.randint(0, 3, (batch_size, img_size, img_size))
    
    print(f"\nInput:")
    print(f"  - Images: {dummy_images.shape}")
    print(f"  - Masks: {dummy_masks.shape}")
    
    # Forward pass
    logits = model(dummy_images)
    print(f"\nOutput logits: {logits.shape}")
    print(f"Expected: ({batch_size}, 3, {img_size}, {img_size})")
    
    # Test training step
    batch = (dummy_images, dummy_masks)
    loss = model.training_step(batch, 0)
    print(f"\nTraining loss: {loss.item():.4f}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel parameters:")
    print(f"  - Total: {total_params:,}")
    print(f"  - Trainable: {trainable_params:,}")
    
    print("\n✓ Test passed!")


