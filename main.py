"""
Main Training Script - Biomass Prediction with PyTorch Lightning
=================================================================

YAML config-based training with experiment tracking.

Usage:
    python main.py --config configs/experiments/exp_vr2_63.yaml
    python main.py --config configs/experiments/exp_vr2_63.yaml --lr 0.001 --epochs 50
    python main.py --config configs/experiments/exp_vr2_63.yaml --new_exp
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
from data import CachedDataModule
from models import BiomassLightningModule
from callbacks import CometArtifactLogger
from utils import (
    get_comet_config,
    load_yaml_config,
    get_next_exp_id,
    get_next_version,
    get_git_hash,
    print_config,
    check_metadata_file
)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train biomass prediction model with PyTorch Lightning',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --config configs/experiments/exp_vr2_63.yaml
  python main.py --config configs/experiments/exp_vr2_63.yaml --lr 0.001 --epochs 50
  python main.py --config configs/experiments/exp_vr2_63.yaml --new_exp
        """
    )
    
    # Config file (required)
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML configuration file')
    
    # Experiment tracking
    parser.add_argument('--exp_id', type=str, default=None,
                        help='Experiment ID (auto-generated if not provided)')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='Experiment name suffix')
    parser.add_argument('--new_exp', action='store_true',
                        help='Auto-generate new experiment ID')
    
    # CLI overrides for data config
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--val_size', type=float, default=None)
    parser.add_argument('--stratify_by', type=str, default=None)
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--features_subdir', type=str, default=None)
    
    # CLI overrides for model config
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=None)
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--num_heads', type=int, default=None)
    
    # CLI overrides for training config
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--constraint_lambda', type=float, default=None)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--accelerator', type=str, default=None)
    parser.add_argument('--devices', type=int, default=None)
    
    # Logging override
    parser.add_argument('--no_comet', action='store_true',
                        help='Disable Comet ML logging')
    
    return parser.parse_args()


def apply_cli_overrides(config: dict, args) -> dict:
    """Apply CLI argument overrides to config"""
    # Data overrides
    if args.batch_size is not None:
        config.setdefault('data', {})['batch_size'] = args.batch_size
    if args.val_size is not None:
        config.setdefault('data', {})['val_size'] = args.val_size
    if args.stratify_by is not None:
        config.setdefault('data', {})['stratify_by'] = args.stratify_by
    if args.num_workers is not None:
        config.setdefault('data', {})['num_workers'] = args.num_workers
    if args.features_subdir is not None:
        config.setdefault('data', {})['features_subdir'] = args.features_subdir
    
    # Model overrides
    if args.hidden_dims is not None:
        config.setdefault('model', {})['hidden_dims'] = args.hidden_dims
    if args.dropout is not None:
        config.setdefault('model', {})['dropout'] = args.dropout
    if args.num_heads is not None:
        config.setdefault('model', {})['num_heads'] = args.num_heads
    
    # Training overrides
    if args.epochs is not None:
        config.setdefault('training', {})['epochs'] = args.epochs
    if args.lr is not None:
        config.setdefault('training', {})['lr'] = args.lr
    if args.constraint_lambda is not None:
        config.setdefault('training', {})['constraint_lambda'] = args.constraint_lambda
    if args.patience is not None:
        config.setdefault('training', {})['patience'] = args.patience
    if args.accelerator is not None:
        config.setdefault('training', {})['accelerator'] = args.accelerator
    if args.devices is not None:
        config.setdefault('training', {})['devices'] = args.devices
    
    # Logging overrides
    if args.no_comet:
        config.setdefault('logging', {})['use_comet'] = False
    
    return config


def main():
    """Main training function"""
    args = parse_args()
    project = Project()
    
    # Load YAML configuration
    print("=" * 60)
    print("Loading configuration...")
    print("=" * 60)
    
    config = load_yaml_config(Path(args.config))
    print(f"Loaded config: {args.config}")
    
    # Apply CLI overrides
    config = apply_cli_overrides(config, args)
    
    # Set seed for reproducibility
    seed = config.get('seed', 42)
    pl.seed_everything(seed, workers=True)
    
    # Determine experiment ID
    if args.exp_id:
        exp_id = args.exp_id
    elif args.new_exp:
        exp_id = get_next_exp_id(project.experiments_dir)
        print(f"Auto-generated experiment ID: {exp_id}")
    elif config.get('exp_id'):
        exp_id = config['exp_id']
    else:
        config_name = Path(args.config).stem
        if config_name.startswith('exp'):
            exp_id = config_name.split('_')[0]
        else:
            exp_id = get_next_exp_id(project.experiments_dir)
    
    # Determine base experiment folder name (without version)
    if args.exp_name:
        exp_folder_base = f"{exp_id}_{args.exp_name}"
    elif config.get('name'):
        exp_folder_base = f"{exp_id}_{config['name']}"
    else:
        exp_folder_base = exp_id
    
    # Get versioned experiment folder name (e.g., exp_vr2_63_reproduce_vr2_63_v1)
    exp_folder_name = get_next_version(project.experiments_dir, exp_folder_base)
    
    config['exp_id'] = exp_id
    config['exp_folder_name'] = exp_folder_name
    
    exp_dir = project.get_experiment_dir(exp_folder_name)
    git_hash = get_git_hash(project.base_dir)
    
    print(f"\nExperiment ID: {exp_id}")
    print(f"Experiment folder: {exp_dir}")
    print(f"Experiment name: {exp_folder_name}")
    print(f"Git hash: {git_hash}")
    
    print_config(config)
    
    # Extract config sections
    data_config = config.get('data', {})
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    logging_config = config.get('logging', {})
    
    # Setup data module with cached features
    print("\nSetting up data module (cached SAM3 features)...")
    
    # Path to cached features
    features_subdir = data_config.get('features_subdir', None)
    if features_subdir:
        metadata_csv = project.cached_features_dir / features_subdir / 'train_features_metadata.csv'
    else:
        metadata_csv = project.cached_features_dir / 'train_features_metadata.csv'
    
    if not check_metadata_file(metadata_csv):
        return
    
    data_module = CachedDataModule(
        metadata_csv=metadata_csv,
        batch_size=data_config.get('batch_size', 32),
        val_size=data_config.get('val_size', 0.2),
        num_workers=data_config.get('num_workers', 4),
        stratify_by=data_config.get('stratify_by', 'State'),
        normalize_targets=data_config.get('normalize_targets', False),
        random_state=seed,
    )
    
    # Get input dimension
    data_module.setup()
    input_dim = data_module.get_input_dim()
    print(f"Input dimension: {input_dim}")
    
    config.setdefault('model', {})['input_dim'] = input_dim
    
    # Setup model
    print("Setting up model...")
    use_attention = model_config.get('use_attention', False)
    
    if use_attention:
        print("Using attention-based regressor")
        if not isinstance(input_dim, tuple):
            raise ValueError(
                f"Attention model requires multi-scale features. "
                f"Expected tuple (num_scales, feature_dim), got {input_dim}. "
                f"Specify features_subdir with multi-scale features in config."
            )
    
    model = BiomassLightningModule(
        input_dim=input_dim,
        hidden_dims=model_config.get('hidden_dims', [512, 256, 128]),
        dropout=model_config.get('dropout', 0.3),
        lr=training_config.get('lr', 0.001),
        constraint_lambda=training_config.get('constraint_lambda', 0.05),
        use_attention=use_attention,
        num_heads=model_config.get('num_heads', 8)
    )
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Setup callbacks
    checkpoint_dir = exp_dir / "checkpoints"
    
    callbacks = [
        ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename='biomass-{epoch:02d}-{val_r2:.4f}',
            monitor='val_r2',
            mode='max',
            save_top_k=3,
            verbose=True
        ),
        EarlyStopping(
            monitor='val_r2',
            patience=training_config.get('patience', 15),
            mode='max',
            verbose=True
        ),
        LearningRateMonitor(logging_interval='epoch'),
        CometArtifactLogger(
            exp_id=exp_id,
            config=config,
            exp_dir=exp_dir,
            project=project
        )
    ]
    
    # Setup logger
    logger = None
    use_comet = logging_config.get('use_comet', True)
    if use_comet and not args.no_comet:
        comet_config = get_comet_config()
        if comet_config:
            logger = CometLogger(
                api_key=comet_config['api_key'],
                project=comet_config['project_name'],
                workspace=comet_config['workspace'],
                offline_directory=str(exp_dir),  # Save offline logs in experiment directory
                name=exp_folder_name  # Use the same versioned name
            )
            logger.log_hyperparams(config)
            print("Comet logging enabled")
            print(f"Experiment name: {exp_folder_name}")
            print(f"View experiment at: https://www.comet.com/{comet_config['workspace']}/{comet_config['project_name']}")
        else:
            print("Warning: Comet logging disabled (set COMET_* vars in .env)")
    
    # Setup trainer
    print("\nInitializing trainer...")
    
    trainer = pl.Trainer(
        max_epochs=training_config.get('epochs', 100),
        accelerator=training_config.get('accelerator', 'auto'),
        devices=training_config.get('devices', 1),
        callbacks=callbacks,
        logger=logger,
        default_root_dir=str(exp_dir),  # Experiment directory for all outputs
        log_every_n_steps=logging_config.get('log_every_n_steps', 10),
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
    best_r2 = trainer.callback_metrics.get('val_r2', None)
    if best_r2 is not None:
        print(f"Best validation R²: {best_r2:.4f}")
    print(f"Best checkpoint: {trainer.checkpoint_callback.best_model_path}")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
