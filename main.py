"""
Main Training Script - Biomass Prediction with PyTorch Lightning
"""
import comet_ml  # Import first to capture all metrics automatically

import argparse
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor
)
from pytorch_lightning.loggers import CometLogger

from Project import Project
from data import BiomassDataModule
from models import BiomassLightningModule
from scripts.train_utils import (
    get_comet_config,
    print_config,
    check_metadata_file
)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train biomass prediction model with PyTorch Lightning'
    )
    
    # Data
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--val_size', type=float, default=0.2)
    parser.add_argument('--stratify_by', type=str, default='State')
    parser.add_argument('--num_workers', type=int, default=4)
    
    # Model
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[512, 256, 128])
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--use_attention', action='store_true', 
                       help='Use attention-based regressor for multi-scale features')
    parser.add_argument('--num_heads', type=int, default=8,
                       help='Number of attention heads (only used with --use_attention)')
    
    # Data
    parser.add_argument('--features_subdir', type=str, default=None,
                       help='Subfolder name for cached features (e.g., multiscale_v1)')
    
    # Training
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--constraint_lambda', type=float, default=0.05)
    
    # Callbacks
    parser.add_argument('--patience', type=int, default=15)
    
    # Logging
    parser.add_argument('--no_comet', action='store_true')
    
    # System
    parser.add_argument('--accelerator', type=str, default='auto')
    parser.add_argument('--devices', type=int, default=1)
    
    return parser.parse_args()


def main():
    """Main training function"""
    args = parse_args()
    
    # Set seed for reproducibility
    pl.seed_everything(42, workers=True)
    
    # Initialize project
    project = Project()
    
    # Configuration
    config = {
        'batch_size': args.batch_size,
        'val_size': args.val_size,
        'stratify_by': args.stratify_by,
        'hidden_dims': args.hidden_dims,
        'dropout': args.dropout,
        'use_attention': args.use_attention,
        'num_heads': args.num_heads,
        'features_subdir': args.features_subdir,
        'epochs': args.epochs,
        'lr': args.lr,
        'constraint_lambda': args.constraint_lambda,
        'patience': args.patience,
    }
    
    print_config(config)
    
    # Check metadata file - use subfolder if specified
    if args.features_subdir:
        metadata_csv = project.cached_features_dir / args.features_subdir / 'train_features_metadata.csv'
    else:
        metadata_csv = project.cached_features_dir / 'train_features_metadata.csv'
    
    if not check_metadata_file(metadata_csv):
        return
    
    # Setup data module
    print("Setting up data module...")
    data_module = BiomassDataModule(
        metadata_csv_path=str(metadata_csv),
        batch_size=args.batch_size,
        val_size=args.val_size,
        num_workers=args.num_workers,
        stratify_by=args.stratify_by,
        normalize_targets=False,
        random_state=42
    )
    
    # Get input dimension
    data_module.setup()
    input_dim = data_module.get_input_dim()
    print(f"Feature dimension: {input_dim}")
    
    # Setup model
    print("Setting up model...")
    if args.use_attention:
        print("Using attention-based regressor")
        if not isinstance(input_dim, tuple):
            raise ValueError(
                f"Attention model requires multi-scale features. "
                f"Expected tuple (num_scales, feature_dim), got {input_dim}. "
                f"Did you specify --features_subdir with multi-scale features?"
            )
    
    model = BiomassLightningModule(
        input_dim=input_dim,
        hidden_dims=args.hidden_dims,
        dropout=args.dropout,
        lr=args.lr,
        constraint_lambda=args.constraint_lambda,
        use_attention=args.use_attention,
        num_heads=args.num_heads
    )
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Setup callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath=project.checkpoint_dir,
            filename='biomass-{epoch:02d}-{val_r2:.4f}',
            monitor='val_r2',
            mode='max',
            save_top_k=3,
            verbose=True
        ),
        EarlyStopping(
            monitor='val_r2',
            patience=args.patience,
            mode='max',
            verbose=True
        ),
        LearningRateMonitor(logging_interval='epoch')
    ]
    
    # Setup logger
    logger = None
    if not args.no_comet:
        comet_config = get_comet_config()
        if comet_config:
            logger = CometLogger(
                api_key=comet_config['api_key'],
                project=comet_config['project_name'],
                workspace=comet_config['workspace']
            )
            logger.log_hyperparams(config)
            print("Comet logging enabled")
            print(f"View experiment at: https://www.comet.com/{comet_config['workspace']}/{comet_config['project_name']}")
        else:
            print("Warning: Comet logging disabled (set COMET_* vars in .env)")
    
    # Setup trainer
    print("\nInitializing trainer...")
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        callbacks=callbacks,
        logger=logger,
        default_root_dir=str(project.logs_dir),
        log_every_n_steps=10,
        deterministic=True,
        enable_progress_bar=True
    )
    
    # Train
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    trainer.fit(model, data_module)
    
    # Print best results
    print("\n" + "="*60)
    print("Training complete!")
    print("="*60)
    print(f"Best validation R²: {trainer.callback_metrics.get('val_r2', 'N/A'):.4f}")
    print(f"Best checkpoint: {trainer.checkpoint_callback.best_model_path}")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
