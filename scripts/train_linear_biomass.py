"""
Phase 2: Train Linear Regression from Segmentation Features to Biomass

Train Ridge regression to predict biomass values from 9 segmentation features:
- Input: 9 features (pixel percentages, mean probs, mean height)
- Output: 5 biomass targets (Dry_Total_g, GDM_g, Dry_Green_g, Dry_Dead_g, Dry_Clover_g)

Usage:
    python scripts/train_linear_biomass.py \
        --features_dir dataset/seg_features/train \
        --train_csv dataset/train.csv \
        --output_dir models/linear_regression \
        --val_split 0.2
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import joblib


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train linear regression from segmentation features to biomass'
    )
    
    parser.add_argument('--features_dir', type=str, required=True,
                        help='Directory containing extracted features')
    parser.add_argument('--train_csv', type=str, required=True,
                        help='CSV file with biomass targets')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for trained models')
    parser.add_argument('--val_split', type=float, default=0.2,
                        help='Validation split fraction (default: 0.2)')
    parser.add_argument('--alphas', nargs='+', type=float,
                        default=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
                        help='Alpha values for Ridge CV')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    
    return parser.parse_args()


def compute_weighted_r2(y_true, y_pred, weights):
    """
    Compute weighted R² score matching competition metric.
    
    Args:
        y_true: Ground truth (N, 5)
        y_pred: Predictions (N, 5)
        weights: Target weights [0.5, 0.2, 0.1, 0.1, 0.1]
    
    Returns:
        Weighted R² score
    """
    # Compute R² for each target
    r2_scores = []
    for i in range(y_true.shape[1]):
        r2 = r2_score(y_true[:, i], y_pred[:, i])
        r2_scores.append(r2)
    
    # Weighted average
    weighted_r2 = np.average(r2_scores, weights=weights)
    
    return weighted_r2, r2_scores


def main():
    """Main function"""
    args = parse_args()
    
    # Setup paths
    features_dir = Path(args.features_dir)
    train_csv = Path(args.train_csv)
    output_dir = Path(args.output_dir)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("PHASE 2: LINEAR REGRESSION TRAINING")
    print("=" * 80)
    
    # Load biomass targets
    print(f"\nLoading biomass targets from {train_csv}...")
    df = pd.read_csv(train_csv)
    
    # Get unique images
    if 'image_id' not in df.columns:
        df['image_id'] = df['sample_id'].str.split('__').str[0]
    
    # Group by image and take mean of targets (5 rows per image)
    target_cols = ['Dry_Total_g', 'GDM_g', 'Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']
    biomass_df = df.groupby('image_id')[target_cols].mean().reset_index()
    
    print(f"Loaded biomass data for {len(biomass_df)} images")
    
    # Load features
    print(f"\nLoading features from {features_dir}...")
    feature_csv = features_dir / "features.csv"
    
    if feature_csv.exists():
        features_df = pd.read_csv(feature_csv)
        print(f"Loaded feature index: {len(features_df)} images")
    else:
        raise FileNotFoundError(f"Feature index not found: {feature_csv}")
    
    # Merge features with biomass targets
    print(f"\nMerging features with biomass targets...")
    merged_df = features_df.merge(biomass_df, on='image_id', how='inner')
    print(f"Merged dataset: {len(merged_df)} images")
    
    # Extract feature matrix X and target matrix Y
    feature_names = [
        'pixel_pct_bg', 'pixel_pct_grass', 'pixel_pct_clover', 'pixel_pct_weed',
        'mean_prob_bg', 'mean_prob_grass', 'mean_prob_clover', 'mean_prob_weed',
        'mean_height'
    ]
    
    X = merged_df[feature_names].values  # (N, 9)
    y = merged_df[target_cols].values  # (N, 5)
    image_ids = merged_df['image_id'].values
    
    print(f"\nDataset shape:")
    print(f"  - Features (X): {X.shape}")
    print(f"  - Targets (y): {y.shape}")
    print(f"  - Feature names: {feature_names}")
    print(f"  - Target names: {target_cols}")
    
    # Train/val split by images
    print(f"\nSplitting dataset (val_split={args.val_split})...")
    X_train, X_val, y_train, y_val, ids_train, ids_val = train_test_split(
        X, y, image_ids,
        test_size=args.val_split,
        random_state=args.seed
    )
    
    print(f"  - Train set: {len(X_train)} images")
    print(f"  - Val set: {len(X_val)} images")
    
    # Standardize features
    print(f"\nStandardizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Train Ridge regression with cross-validation
    print(f"\nTraining Ridge regression with cross-validation...")
    print(f"  - Alpha candidates: {args.alphas}")
    
    # Train separate model for each target
    models = {}
    best_alphas = {}
    
    for i, target_name in enumerate(target_cols):
        print(f"\n  Training model for {target_name}...")
        
        # Ridge CV
        ridge_cv = RidgeCV(alphas=args.alphas, cv=5)
        ridge_cv.fit(X_train_scaled, y_train[:, i])
        
        best_alpha = ridge_cv.alpha_
        best_alphas[target_name] = best_alpha
        models[target_name] = ridge_cv
        
        print(f"    Best alpha: {best_alpha:.4f}")
    
    # Evaluate on validation set
    print(f"\n{'='*80}")
    print("VALIDATION RESULTS")
    print(f"{'='*80}")
    
    # Make predictions
    y_pred_train = np.zeros_like(y_train)
    y_pred_val = np.zeros_like(y_val)
    
    for i, target_name in enumerate(target_cols):
        y_pred_train[:, i] = models[target_name].predict(X_train_scaled)
        y_pred_val[:, i] = models[target_name].predict(X_val_scaled)
    
    # Compute metrics
    target_weights = [0.5, 0.2, 0.1, 0.1, 0.1]  # Competition weights
    
    # Training metrics
    train_weighted_r2, train_r2_scores = compute_weighted_r2(
        y_train, y_pred_train, target_weights
    )
    
    # Validation metrics
    val_weighted_r2, val_r2_scores = compute_weighted_r2(
        y_val, y_pred_val, target_weights
    )
    
    print(f"\nTraining metrics:")
    print(f"  - Weighted R²: {train_weighted_r2:.4f}")
    for i, target_name in enumerate(target_cols):
        print(f"  - R² ({target_name}): {train_r2_scores[i]:.4f}")
    
    print(f"\nValidation metrics:")
    print(f"  - Weighted R²: {val_weighted_r2:.4f}")
    for i, target_name in enumerate(target_cols):
        rmse = np.sqrt(mean_squared_error(y_val[:, i], y_pred_val[:, i]))
        print(f"  - R² ({target_name}): {val_r2_scores[i]:.4f}, RMSE: {rmse:.2f}")
    
    # Save models and scaler
    print(f"\n{'='*80}")
    print("SAVING MODELS")
    print(f"{'='*80}")
    
    # Save individual models
    for target_name, model in models.items():
        model_path = output_dir / f"ridge_{target_name}.pkl"
        joblib.dump(model, model_path)
        print(f"  - Saved {target_name} model to {model_path}")
    
    # Save scaler
    scaler_path = output_dir / "scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"  - Saved scaler to {scaler_path}")
    
    # Save metadata
    metadata = {
        'feature_names': feature_names,
        'target_names': target_cols,
        'best_alphas': best_alphas,
        'train_weighted_r2': train_weighted_r2,
        'val_weighted_r2': val_weighted_r2,
        'train_size': len(X_train),
        'val_size': len(X_val),
        'target_weights': target_weights
    }
    
    import json
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  - Saved metadata to {metadata_path}")
    
    # Save predictions for analysis
    train_results = pd.DataFrame({
        'image_id': ids_train,
        **{f'true_{col}': y_train[:, i] for i, col in enumerate(target_cols)},
        **{f'pred_{col}': y_pred_train[:, i] for i, col in enumerate(target_cols)}
    })
    train_results.to_csv(output_dir / "train_predictions.csv", index=False)
    
    val_results = pd.DataFrame({
        'image_id': ids_val,
        **{f'true_{col}': y_val[:, i] for i, col in enumerate(target_cols)},
        **{f'pred_{col}': y_pred_val[:, i] for i, col in enumerate(target_cols)}
    })
    val_results.to_csv(output_dir / "val_predictions.csv", index=False)
    
    print(f"\n{'='*80}")
    print("PHASE 2 TRAINING COMPLETE!")
    print(f"{'='*80}")
    print(f"\nBest validation weighted R²: {val_weighted_r2:.4f}")
    print(f"Models saved to: {output_dir}")
    
    # Check if target met
    if val_weighted_r2 >= 0.3:
        print(f"\n✓ Baseline target met (weighted R² >= 0.30)")
        print(f"  - This validates the segmentation-based approach")
        print(f"  - Consider implementing Phase 3 (end-to-end CNN) for better results")
    else:
        print(f"\n⚠ Baseline target not met (weighted R² < 0.30)")
        print(f"  - Current: {val_weighted_r2:.4f}")
        print(f"  - Consider:")
        print(f"    - Improving segmentation model quality")
        print(f"    - Adding more features")
        print(f"    - Using non-linear regression")


if __name__ == '__main__':
    main()



