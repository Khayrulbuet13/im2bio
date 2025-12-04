"""
BiomassLightningModule - PyTorch Lightning wrapper for biomass prediction
"""
import torch
import pytorch_lightning as pl
from .BiomassRegressor import BiomassRegressor
from .AttentionBiomassRegressor import AttentionBiomassRegressor
from .resnet50_fpn_encoder import ResNet50FPNEncoder
from losses import ConstraintAwareLoss
from metrics import WeightedR2Metric, compute_individual_r2


class BiomassLightningModule(pl.LightningModule):
    """
    PyTorch Lightning module for biomass prediction.
    
    Handles training, validation, and optimization configuration.
    """
    
    def __init__(
        self,
        hidden_dims=[512, 256, 128],
        dropout=0.3,
        lr=0.001,
        constraint_lambda=1.0,
        target_weights=None,
        use_attention=False,
        num_heads=8,
        encoder_trainable=True,
        encoder_pretrained=True
    ):
        """
        Args:
            hidden_dims: List of hidden layer dimensions (only used for non-attention model)
            dropout: Dropout probability
            lr: Learning rate
            constraint_lambda: Weight for constraint penalty
            target_weights: Weights for each target (default: competition weights)
            use_attention: Whether to use attention-based regressor
            num_heads: Number of attention heads (only used if use_attention=True)
            encoder_trainable: Whether to fine-tune the ResNet50 backbone
            encoder_pretrained: Whether to use ImageNet pretrained weights
        """
        super().__init__()
        
        # Save hyperparameters
        self.save_hyperparameters()
        
        # Initialize ResNet50 FPN encoder
        print(f"Initializing ResNet50 FPN encoder...")
        self.encoder = ResNet50FPNEncoder(
            pretrained=encoder_pretrained,
            trainable=encoder_trainable,
            fpn_out_channels=256
        )
        print(f"ResNet50 FPN encoder initialized. Output shape: (4, 256)")
        
        # ResNet50 FPN always outputs (4, 256)
        input_dim = (4, 256)
        
        # Model selection based on use_attention flag
        if use_attention:
            # Multi-scale attention-based model
            # input_dim should be tuple (num_scales, feature_dim) e.g., (4, 256)
            if isinstance(input_dim, tuple):
                num_scales, feature_dim = input_dim
            else:
                raise ValueError(
                    f"For attention model, input_dim must be tuple (num_scales, feature_dim), "
                    f"got {input_dim}"
                )
            
            self.model = AttentionBiomassRegressor(
                feature_dim=feature_dim,
                num_scales=num_scales,
                num_heads=num_heads,
                dropout=dropout,
                hidden_dim=hidden_dims[0] if hidden_dims else 128
            )
        else:
            # Traditional MLP model
            # input_dim should be int for single-scale features
            if isinstance(input_dim, tuple):
                # Flatten multi-scale features for traditional model
                input_dim = input_dim[0] * input_dim[1]
            
            self.model = BiomassRegressor(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                dropout=dropout
            )
        
        # Loss function
        self.criterion = ConstraintAwareLoss(
            constraint_lambda=constraint_lambda,
            target_weights=target_weights
        )
        
        # Metrics
        self.train_metric = WeightedR2Metric(target_weights=target_weights)
        self.val_metric = WeightedR2Metric(target_weights=target_weights)
        
        # Store predictions and targets for epoch-end metrics
        self.validation_step_outputs = []
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Raw images (batch_size, 3, H, W)
        
        Returns:
            predictions: (batch_size, 5) biomass target predictions
        """
        # Extract features using ResNet50 FPN encoder
        # x is raw images: (batch_size, 3, H, W)
        features = self.encoder(x)  # -> (batch_size, 4, 256)
        
        # Handle both attention and non-attention models
        if self.hparams.use_attention:
            # Attention model can return attention weights
            return self.model(features, return_attention=False)
        else:
            # Flatten multi-scale features for non-attention model
            if len(features.shape) == 3:  # (batch_size, num_scales, feature_dim)
                features = features.flatten(start_dim=1)  # -> (batch_size, num_scales * feature_dim)
            # Regular model only returns predictions
            return self.model(features)
    
    def training_step(self, batch, batch_idx):
        """
        Training step.
        
        Args:
            batch: Tuple of (images, targets) where images are raw RGB images
        """
        images, targets = batch
        predictions = self(images)
        
        # Compute loss with components
        loss_dict = self.criterion(predictions, targets, return_components=True)
        loss = loss_dict['total_loss']
        
        # Log losses
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_pred_loss', loss_dict['prediction_loss'], prog_bar=False)
        self.log('train_constraint_penalty', loss_dict['constraint_penalty'], prog_bar=False)
        
        # Update metric
        self.train_metric.update(predictions, targets)
        
        return loss
    
    def on_train_epoch_end(self):
        """Called at the end of training epoch"""
        # Compute and log training R²
        train_r2 = self.train_metric.compute()
        self.log('train_r2', train_r2, prog_bar=True)
        self.train_metric.reset()
    
    def validation_step(self, batch, batch_idx):
        """Validation step"""
        images, targets = batch
        
        # Extract features using encoder
        features = self.encoder(images)
        
        # Get predictions (and optionally attention weights for analysis)
        if self.hparams.use_attention:
            predictions, attention_weights = self.model(features, return_attention=True)
            # Store attention weights for first batch only (for visualization)
            if batch_idx == 0:
                self.log('val_attn_mean', attention_weights.mean(), prog_bar=False, sync_dist=True)
        else:
            # Use forward method which handles encoder
            predictions = self(images)
            attention_weights = None
        
        # Compute loss
        loss_dict = self.criterion(predictions, targets, return_components=True)
        loss = loss_dict['total_loss']
        
        # Log losses (sync_dist for multi-GPU)
        self.log('val_loss', loss, prog_bar=True, sync_dist=True)
        self.log('val_pred_loss', loss_dict['prediction_loss'], prog_bar=False, sync_dist=True)
        self.log('val_constraint_penalty', loss_dict['constraint_penalty'], prog_bar=False, sync_dist=True)
        
        # Store for epoch-end computation
        output_dict = {
            'predictions': predictions.detach(),
            'targets': targets.detach()
        }
        if attention_weights is not None and batch_idx == 0:
            output_dict['attention_weights'] = attention_weights.detach()
        
        self.validation_step_outputs.append(output_dict)
        
        return loss
    
    def on_validation_epoch_end(self):
        """Called at the end of validation epoch"""
        # Gather all predictions and targets
        all_predictions = torch.cat([x['predictions'] for x in self.validation_step_outputs])
        all_targets = torch.cat([x['targets'] for x in self.validation_step_outputs])
        
        # Compute overall weighted R²
        self.val_metric.reset()
        self.val_metric.update(all_predictions, all_targets)
        val_r2_dict = self.val_metric.compute(return_individual=True)
        
        # Log metrics (sync_dist for multi-GPU)
        self.log('val_r2', val_r2_dict['weighted_r2'], prog_bar=True, sync_dist=True)
        for name, score in val_r2_dict['individual_r2'].items():
            self.log(f'val_r2_{name}', score, prog_bar=False, sync_dist=True)
        
        # Clear stored outputs
        self.validation_step_outputs.clear()
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler"""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        
        scheduler = {
            'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='max',
                factor=0.5,
                patience=5
            ),
            'monitor': 'val_r2',
            'interval': 'epoch',
            'frequency': 1
        }
        
        return [optimizer], [scheduler]
    
    def predict_step(self, batch, batch_idx):
        """Prediction step for inference"""
        images, _ = batch
        return self(images)

