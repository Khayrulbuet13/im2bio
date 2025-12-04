"""
Main Training Script for ResNet50 + FPN Biomass Prediction
===========================================================

On-the-fly training with ResNet50+FPN encoder and Albumentations augmentation.

Usage:
    python main_resnet50.py --config configs/experiments/resnet50_fpn.yaml
    python main_resnet50.py --config configs/experiments/resnet50_fpn.yaml --lr 0.0001 --epochs 50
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
from data import ResNet50DataModule
from models import BiomassLightningModule
from callbacks import CometArtifactLogger
from utils import (
    get_comet_config,
    load_yaml_config,
    get_next_exp_id,
    get_next_version,
    get_git_hash,
    print_config
)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train ResNet50+FPN biomass prediction model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main_resnet50.py --config configs/experiments/resnet50_fpn.yaml
  python main_resnet50.py --config configs/experiments/resnet50_fpn.yaml --lr 0.0001 --epochs 50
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
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--image_size', type=int, default=None)

    # CLI overrides for model config
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=None)
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--num_heads', type=int, default=None)
    parser.add_argument('--encoder_trainable', action='store_true', default=None)
    parser.add_argument('--encoder_frozen', dest='encoder_trainable', action='store_false')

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
    if args.num_workers is not None:
        config.setdefault('data', {})['num_workers'] = args.num_workers
    if args.image_size is not None:
        config.setdefault('data', {})['image_size'] = args.image_size

    # Model overrides
    if args.hidden_dims is not None:
        config.setdefault('model', {})['hidden_dims'] = args.hidden_dims
    if args.dropout is not None:
        config.setdefault('model', {})['dropout'] = args.dropout
    if args.num_heads is not None:
        config.setdefault('model', {})['num_heads'] = args.num_heads
    if args.encoder_trainable is not None:
        config.setdefault('model', {})['encoder_trainable'] = args.encoder_trainable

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

    # Get versioned experiment folder name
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

    # Setup ResNet50 data module with on-the-fly augmentation
    print("\nSetting up ResNet50 data module (on-the-fly augmentation)...")

    train_csv = project.base_dir / data_config.get('train_csv', 'dataset/train.csv')
    data_dir = project.base_dir / data_config.get('data_dir', 'dataset')

    data_module = ResNet50DataModule(
        train_csv=train_csv,
        data_dir=data_dir,
        batch_size=data_config.get('batch_size', 32),
        val_size=data_config.get('val_size', 0.2),
        num_workers=data_config.get('num_workers', 4),
        stratify_by=data_config.get('stratify_by', 'State'),
        image_size=data_config.get('image_size', 2000),
        normalize_targets=data_config.get('normalize_targets', False),
        random_state=seed,
    )

    # Setup model with ResNet50+FPN encoder
    print("\nSetting up ResNet50+FPN model...")
    use_attention = model_config.get('use_attention', True)

    model = BiomassLightningModule(
        hidden_dims=model_config.get('hidden_dims', [512, 256, 128]),
        dropout=model_config.get('dropout', 0.3),
        lr=training_config.get('lr', 0.0001),
        constraint_lambda=training_config.get('constraint_lambda', 0.05),
        use_attention=use_attention,
        num_heads=model_config.get('num_heads', 8),
        encoder_trainable=model_config.get('encoder_trainable', True),
        encoder_pretrained=model_config.get('encoder_pretrained', True)
    )

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {total_params - trainable_params:,}")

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
    use_comet = logging_config.get('use_comet', False)
    if use_comet and not args.no_comet:
        comet_config = get_comet_config()
        if comet_config:
            logger = CometLogger(
                api_key=comet_config['api_key'],
                project=comet_config['project_name'],
                workspace=comet_config['workspace'],
                offline_directory=str(exp_dir),
                name=exp_folder_name
            )
            logger.log_hyperparams(config)
            print("Comet logging enabled")
            print(f"Experiment name: {exp_folder_name}")
            print(f"View experiment at: https://www.comet.com/{comet_config['workspace']}/{comet_config['project_name']}")
        else:
            print("Warning: Comet logging disabled (set COMET_* vars in .env)")

    # Setup trainer
    print("\nInitializing trainer...")
    
    # Multi-GPU training settings
    num_gpus = training_config.get('devices', 1)
    strategy = training_config.get('strategy', 'auto')
    precision = training_config.get('precision', '32-true')
    
    print(f"Training configuration:")
    print(f"  - GPUs: {num_gpus}")
    print(f"  - Strategy: {strategy}")
    print(f"  - Precision: {precision}")
    print(f"  - Batch size per GPU: {data_config.get('batch_size', 32) // num_gpus if num_gpus > 1 else data_config.get('batch_size', 32)}")
    print(f"  - Effective batch size: {data_config.get('batch_size', 32)}")

    trainer = pl.Trainer(
        max_epochs=training_config.get('epochs', 100),
        accelerator=training_config.get('accelerator', 'auto'),
        devices=num_gpus,
        strategy=strategy,
        precision=precision,
        callbacks=callbacks,
        logger=logger,
        default_root_dir=str(exp_dir),
        log_every_n_steps=logging_config.get('log_every_n_steps', 10),
        deterministic=True if num_gpus == 1 else False,  # Deterministic only for single GPU
        enable_progress_bar=True,
        sync_batchnorm=training_config.get('sync_batchnorm', False),
        gradient_clip_val=training_config.get('gradient_clip_val', None),
        benchmark=training_config.get('benchmark', True),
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

