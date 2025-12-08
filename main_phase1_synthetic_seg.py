"""
Phase 1 Training Script: Synthetic Segmentation

Train dual-head DeepLabv3+ on synthetic data for:
- Segmentation: 4 classes (background, grass, clover, weed)
- Height prediction: Continuous vegetation density

This is Phase 1 of the semi-supervised approach from the paper:
"Semi-supervised dry herbage mass estimation using automatic data and synthetic images"

Usage:
    python main_phase1_synthetic_seg.py --config configs/experiments/phase1_synthetic_seg.yaml
    python main_phase1_synthetic_seg.py --config configs/experiments/phase1_synthetic_seg.yaml --devices 4
"""

import argparse
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor
)
from pytorch_lightning.loggers import CSVLogger, CometLogger

from Project import Project
from data.SyntheticSegDataModule import SyntheticSegDataModule
from models.DeepLabSyntheticModule import DeepLabSyntheticModule
from utils import (
    load_yaml_config,
    get_next_version,
    print_config
)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Phase 1: Train dual-head DeepLab on synthetic data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main_phase1_synthetic_seg.py --config configs/experiments/phase1_synthetic_seg.yaml
  python main_phase1_synthetic_seg.py --config configs/experiments/phase1_synthetic_seg.yaml --devices 4
  python main_phase1_synthetic_seg.py --config configs/experiments/phase1_synthetic_seg.yaml --epochs 50
        """
    )

    # Config file (required)
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML configuration file')

    # CLI overrides
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--devices', type=int, default=None)
    parser.add_argument('--no_pretrained', action='store_true',
                        help='Do not use pretrained encoder weights')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume training from')

    return parser.parse_args()


def apply_cli_overrides(config: dict, args) -> dict:
    """Apply CLI argument overrides to config"""
    if args.batch_size is not None:
        config.setdefault('data', {})['batch_size'] = args.batch_size
    if args.lr is not None:
        config.setdefault('training', {})['lr'] = args.lr
    if args.epochs is not None:
        config.setdefault('training', {})['epochs'] = args.epochs
    if args.devices is not None:
        config.setdefault('training', {})['devices'] = args.devices
    if args.no_pretrained:
        config.setdefault('model', {})['pretrained'] = False
    
    return config


def main():
    """Main training function"""
    args = parse_args()
    project = Project()

    # Load configuration
    print("=" * 80)
    print("PHASE 1: SYNTHETIC SEGMENTATION TRAINING")
    print("=" * 80)

    config = load_yaml_config(Path(args.config))
    print(f"\nLoaded config: {args.config}")

    # Apply CLI overrides
    config = apply_cli_overrides(config, args)

    # Set seed for reproducibility
    seed = config.get('seed', 42)
    pl.seed_everything(seed, workers=True)

    # Determine experiment folder
    exp_id = config.get('exp_id', 'phase1_synthetic')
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

    # Setup data module
    print("\n" + "=" * 80)
    print("Setting up data module...")
    print("=" * 80)

    data_dir = project.base_dir / data_config.get('data_dir', 'dataset/synthetic/generated')

    data_module = SyntheticSegDataModule(
        data_dir=data_dir,
        batch_size=data_config.get('batch_size', 4),
        val_size=data_config.get('val_size', 0.2),
        num_workers=data_config.get('num_workers', 4),
        image_size=data_config.get('image_size', 1024),
        random_state=seed
    )

    # Setup model
    print("\n" + "=" * 80)
    print("Setting up DeepLab dual-head model...")
    print("=" * 80)

    model = DeepLabSyntheticModule(
        num_classes=model_config.get('num_classes', 4),
        lr=training_config.get('lr', 1e-5),
        weight_decay=training_config.get('weight_decay', 4e-6),
        pretrained=model_config.get('pretrained', True),
        backbone=model_config.get('backbone', 'xception65'),
        output_stride=model_config.get('output_stride', 4),
        atrous_rates=model_config.get('atrous_rates', [6, 12, 18]),
        multi_scale=model_config.get('multi_scale', [1.0, 0.75, 0.5]),
        optimizer=training_config.get('optimizer', 'Adam')
    )

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters:")
    print(f"  - Total: {total_params:,}")
    print(f"  - Trainable: {trainable_params:,}")

    # Setup callbacks
    checkpoint_dir = exp_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    callbacks = []
    
    # Model checkpoint
    if callbacks_config.get('model_checkpoint', {}).get('enabled', True):
        ckpt_config = callbacks_config.get('model_checkpoint', {})
        callbacks.append(ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename=ckpt_config.get('filename', 'phase1-synthetic-{epoch:02d}-{val_miou:.4f}'),
            monitor=ckpt_config.get('monitor', 'val_miou'),
            mode=ckpt_config.get('mode', 'max'),
            save_top_k=ckpt_config.get('save_top_k', 3),
            verbose=True
        ))
    
    # Early stopping
    if callbacks_config.get('early_stopping', {}).get('enabled', True):
        es_config = callbacks_config.get('early_stopping', {})
        callbacks.append(EarlyStopping(
            monitor=es_config.get('monitor', 'val_miou'),
            patience=es_config.get('patience', 10),
            mode=es_config.get('mode', 'max'),
            check_on_train_epoch_end=es_config.get('check_on_train_epoch_end', False),
            strict=es_config.get('strict', True),
            verbose=True
        ))
    
    # Learning rate monitor
    callbacks.append(LearningRateMonitor(logging_interval='epoch'))

    # Setup loggers
    loggers = [CSVLogger(save_dir=str(exp_dir), name="logs")]
    
    # Add Comet logger if enabled
    if logging_config.get('use_comet', False):
        print("\nSetting up Comet logger...")
        try:
            from dotenv import load_dotenv
            import os
            
            # Load .env file for Comet credentials
            load_dotenv()
            
            comet_logger = CometLogger(
                api_key=os.getenv('COMET_API_KEY'),
                project=os.getenv('COMET_PROJECT_NAME', 'biomass-prediction'),
                workspace=os.getenv('COMET_WORKSPACE'),
                name=exp_folder_name,
                offline_directory=str(exp_dir)
            )
            loggers.append(comet_logger)
            print(f"✓ Comet logger enabled: {os.getenv('COMET_PROJECT_NAME')}")
        except Exception as e:
            print(f"⚠ Warning: Could not initialize Comet logger: {e}")
            print("  Continuing with CSV logging only...")
    
    logger = loggers if len(loggers) > 1 else loggers[0]

    # Setup trainer
    print("\n" + "=" * 80)
    print("Initializing trainer...")
    print("=" * 80)
    
    num_gpus = training_config.get('devices', 1)
    strategy = training_config.get('strategy', 'auto')
    precision = training_config.get('precision', '32-true')
    
    # Get training epochs
    max_epochs = training_config.get('epochs', 30)  # Default: 30 epochs
    
    print(f"\nTraining configuration:")
    print(f"  - Max epochs: {max_epochs}")
    print(f"  - GPUs: {num_gpus}")
    print(f"  - Strategy: {strategy}")
    print(f"  - Precision: {precision}")
    print(f"  - Batch size: {data_config.get('batch_size', 11)}")
    print(f"  - Learning rate: {training_config.get('lr', 1e-5)}")
    print(f"  - Optimizer: {training_config.get('optimizer', 'Adam')}")
    print(f"  - Backbone: {model_config.get('backbone', 'xception65')}")

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=training_config.get('accelerator', 'auto'),
        devices=num_gpus,
        strategy=strategy,
        precision=precision,
        callbacks=callbacks,
        logger=logger,
        default_root_dir=str(exp_dir),
        log_every_n_steps=logging_config.get('log_every_n_steps', 100),
        enable_progress_bar=True,
        gradient_clip_val=training_config.get('gradient_clip_val', None),
        accumulate_grad_batches=training_config.get('accumulate_grad_batches', 1),
    )

    # Train
    print("\n" + "=" * 80)
    print("Starting Phase 1 training...")
    print("=" * 80 + "\n")

    # Resume from checkpoint if provided
    ckpt_path = args.resume if args.resume else None
    if ckpt_path:
        print(f"⚡ Resuming from checkpoint: {ckpt_path}\n")
    
    trainer.fit(model, data_module, ckpt_path=ckpt_path)

    # Print best results
    print("\n" + "=" * 80)
    print("Phase 1 training complete!")
    print("=" * 80)
    
    best_miou = trainer.callback_metrics.get('val_miou', None)
    if best_miou is not None:
        print(f"Best validation mIoU: {best_miou:.4f}")
    
    best_ckpt = trainer.checkpoint_callback.best_model_path
    print(f"Best checkpoint: {best_ckpt}")
    
    # Check if validation target met
    validation_target = config.get('validation_target', {})
    min_miou = validation_target.get('min_miou', 0.7)
    
    if best_miou is not None and best_miou >= min_miou:
        print(f"\n✓ Validation target met (mIoU >= {min_miou:.2f})")
        print(f"  Ready for Phase 2 (feature extraction and linear regression)")
    else:
        print(f"\n⚠ Validation target not met (mIoU < {min_miou:.2f})")
        print(f"  Consider:")
        print(f"    - Training longer")
        print(f"    - Adjusting learning rate")
        print(f"    - Checking data quality")
    
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()


