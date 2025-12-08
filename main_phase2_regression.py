"""
Phase 2 Training Script: Biomass Regression

Train regression head on top of frozen segmentation to predict biomass.

This is the second phase of the two-phase approach:
- Phase 1: Learned to segment vegetation types (completed)
- Phase 2: Convert segmentation to biomass predictions (this script)

Usage:
    python main_phase2_regression.py --config configs/experiments/phase2_regression.yaml
    python main_phase2_regression.py --config configs/experiments/phase2_regression.yaml --seg_ckpt path/to/phase1/best.ckpt
"""

import argparse
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor
)
from pytorch_lightning.loggers import CSVLogger

from Project import Project
from data import ResNet50DataModule  # Reuse existing datamodule for regression
from models.DeepLabRegressionModule import DeepLabRegressionModule
from utils import (
    load_yaml_config,
    get_next_version,
    print_config
)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Phase 2: Train biomass regression on frozen segmentation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main_phase2_regression.py --config configs/experiments/phase2_regression.yaml
  python main_phase2_regression.py --config configs/experiments/phase2_regression.yaml --seg_ckpt experiments/phase1/best.ckpt
        """
    )

    # Config file (required)
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML configuration file')

    # CLI overrides
    parser.add_argument('--seg_ckpt', type=str, default=None,
                        help='Path to Phase 1 segmentation checkpoint')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--devices', type=int, default=None)
    parser.add_argument('--no_multiscale', action='store_true',
                        help='Disable multi-scale inference')

    return parser.parse_args()


def apply_cli_overrides(config: dict, args) -> dict:
    """Apply CLI argument overrides to config"""
    if args.seg_ckpt is not None:
        config.setdefault('model', {})['segmentation_ckpt'] = args.seg_ckpt
    if args.batch_size is not None:
        config.setdefault('data', {})['batch_size'] = args.batch_size
    if args.lr is not None:
        config.setdefault('training', {})['lr'] = args.lr
    if args.epochs is not None:
        config.setdefault('training', {})['epochs'] = args.epochs
    if args.devices is not None:
        config.setdefault('training', {})['devices'] = args.devices
    if args.no_multiscale:
        config.setdefault('model', {})['use_multiscale_inference'] = False
    
    return config


def main():
    """Main training function"""
    args = parse_args()
    project = Project()

    # Load configuration
    print("=" * 80)
    print("PHASE 2: BIOMASS REGRESSION TRAINING")
    print("=" * 80)

    config = load_yaml_config(Path(args.config))
    print(f"\nLoaded config: {args.config}")

    # Apply CLI overrides
    config = apply_cli_overrides(config, args)

    # Set seed for reproducibility
    seed = config.get('seed', 42)
    pl.seed_everything(seed, workers=True)

    # Determine experiment folder
    exp_id = config.get('exp_id', 'phase2_reg')
    exp_name = config.get('name', 'default')
    exp_folder_base = f"{exp_id}_{exp_name}"
    
    exp_folder_name = get_next_version(project.experiments_dir, exp_folder_base)
    exp_dir = project.get_experiment_dir(exp_folder_name)
    
    print(f"\nExperiment: {exp_folder_name}")
    print(f"Directory: {exp_dir}")

    print_config(config)

    # Extract config sections
    data_config = config.get('data', {})
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    callbacks_config = config.get('callbacks', {})
    logging_config = config.get('logging', {})

    # Verify Phase 1 checkpoint exists
    seg_ckpt = model_config.get('segmentation_ckpt')
    if not seg_ckpt:
        raise ValueError("segmentation_ckpt must be specified in config or via --seg_ckpt")
    
    seg_ckpt_path = Path(seg_ckpt)
    if not seg_ckpt_path.exists():
        # Try relative to project root
        seg_ckpt_path = project.base_dir / seg_ckpt
        if not seg_ckpt_path.exists():
            raise FileNotFoundError(f"Segmentation checkpoint not found: {seg_ckpt}")
    
    print(f"\nPhase 1 checkpoint: {seg_ckpt_path}")

    # Setup data module (reuse ResNet50DataModule for regression)
    print("\n" + "=" * 80)
    print("Setting up data module...")
    print("=" * 80)

    train_csv = project.base_dir / data_config.get('train_csv', 'dataset/train.csv')
    data_dir = project.base_dir / data_config.get('data_dir', 'dataset')

    data_module = ResNet50DataModule(
        train_csv=train_csv,
        data_dir=data_dir,
        batch_size=data_config.get('batch_size', 32),
        val_size=data_config.get('val_size', 0.2),
        num_workers=data_config.get('num_workers', 4),
        stratify_by=data_config.get('stratify_by', 'State'),
        image_size=data_config.get('image_size', 768),
        normalize_targets=data_config.get('normalize_targets', False),
        random_state=seed
    )

    # Setup model
    print("\n" + "=" * 80)
    print("Setting up Phase 2 regression model...")
    print("=" * 80)

    model = DeepLabRegressionModule(
        segmentation_ckpt=str(seg_ckpt_path),
        hidden_dims=model_config.get('hidden_dims', [64, 128]),
        dropout=model_config.get('dropout', 0.3),
        lr=training_config.get('lr', 1e-4),
        constraint_lambda=training_config.get('constraint_lambda', 0.05),
        target_weights=config.get('target_weights', None),
        use_multiscale_inference=model_config.get('use_multiscale_inference', True),
        multiscale_scales=model_config.get('multiscale_scales', [0.5, 0.75, 1.0])
    )

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    print(f"\nModel parameters:")
    print(f"  - Total: {total_params:,}")
    print(f"  - Trainable (regression head): {trainable_params:,}")
    print(f"  - Frozen (segmentation): {frozen_params:,}")
    print(f"  - Training only {trainable_params/total_params*100:.1f}% of parameters")

    # Setup callbacks
    checkpoint_dir = exp_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    callbacks = []
    
    # Model checkpoint
    if callbacks_config.get('model_checkpoint', {}).get('enabled', True):
        ckpt_config = callbacks_config.get('model_checkpoint', {})
        callbacks.append(ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename=ckpt_config.get('filename', 'phase2-{epoch:02d}-{val_r2:.4f}'),
            monitor=ckpt_config.get('monitor', 'val_r2'),
            mode=ckpt_config.get('mode', 'max'),
            save_top_k=ckpt_config.get('save_top_k', 3),
            verbose=True
        ))
    
    # Early stopping
    if callbacks_config.get('early_stopping', {}).get('enabled', True):
        es_config = callbacks_config.get('early_stopping', {})
        callbacks.append(EarlyStopping(
            monitor=es_config.get('monitor', 'val_r2'),
            patience=es_config.get('patience', 10),
            mode=es_config.get('mode', 'max'),
            verbose=True
        ))
    
    # Learning rate monitor
    callbacks.append(LearningRateMonitor(logging_interval='epoch'))

    # Setup logger
    logger = CSVLogger(save_dir=str(exp_dir), name="logs")

    # Setup trainer
    print("\n" + "=" * 80)
    print("Initializing trainer...")
    print("=" * 80)
    
    num_gpus = training_config.get('devices', 1)
    strategy = training_config.get('strategy', 'auto')
    precision = training_config.get('precision', '32-true')
    max_epochs = training_config.get('epochs', 50)
    
    print(f"\nTraining configuration:")
    print(f"  - Max epochs: {max_epochs}")
    print(f"  - GPUs: {num_gpus}")
    print(f"  - Strategy: {strategy}")
    print(f"  - Precision: {precision}")
    print(f"  - Batch size: {data_config.get('batch_size', 32)}")
    print(f"  - Multi-scale inference: {model_config.get('use_multiscale_inference', True)}")

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=training_config.get('accelerator', 'auto'),
        devices=num_gpus,
        strategy=strategy,
        precision=precision,
        callbacks=callbacks,
        logger=logger,
        default_root_dir=str(exp_dir),
        log_every_n_steps=logging_config.get('log_every_n_steps', 50),
        enable_progress_bar=True
    )

    # Train
    print("\n" + "=" * 80)
    print("Starting Phase 2 training...")
    print("=" * 80 + "\n")

    trainer.fit(model, data_module)

    # Print best results
    print("\n" + "=" * 80)
    print("Phase 2 training complete!")
    print("=" * 80)
    
    best_r2 = trainer.callback_metrics.get('val_r2', None)
    if best_r2 is not None:
        print(f"Best validation R²: {best_r2:.4f}")
    
    best_ckpt = trainer.checkpoint_callback.best_model_path
    print(f"Best checkpoint: {best_ckpt}")
    
    print("\n✓ Two-phase DeepLabv3+ pipeline complete!")
    print("  - Phase 1: Segmentation trained")
    print("  - Phase 2: Regression trained")
    print("  - Ready for inference with multi-scale TTA")
    
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()


