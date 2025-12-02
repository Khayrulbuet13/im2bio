"""
Setup Verification Script

Checks that all components are properly configured before running the pipeline.
"""
import sys
from pathlib import Path
import json

def check_mark(condition, message):
    """Print check mark or X based on condition"""
    symbol = "✓" if condition else "✗"
    status = "OK" if condition else "FAIL"
    print(f"  [{symbol}] {message}: {status}")
    return condition

def main():
    print("="*60)
    print("Biomass Prediction Pipeline - Setup Verification")
    print("="*60)
    
    all_checks_passed = True
    
    # Check 1: Project structure
    print("\n1. Checking project structure...")
    base_dir = Path(__file__).parent
    required_dirs = [
        'data', 'models', 'losses', 'metrics', 'scripts',
        'checkpoint', 'cached_features'
    ]
    for dir_name in required_dirs:
        exists = (base_dir / dir_name).exists()
        all_checks_passed &= check_mark(exists, f"Directory '{dir_name}' exists")
    
    # Check 2: Required files
    print("\n2. Checking required files...")
    required_files = [
        'Project.py',
        'main.py',
        'utils.py',
        'requirements.txt',
        'data/BiomassDataset.py',
        'data/preprocessing.py',
        'models/sam3_encoder.py',
        'models/BiomassRegressor.py',
        'losses/constraint_loss.py',
        'metrics/weighted_r2.py',
        'scripts/extract_features.py',
    ]
    for file_path in required_files:
        exists = (base_dir / file_path).exists()
        all_checks_passed &= check_mark(exists, f"File '{file_path}' exists")
    
    # Check 3: Environment configuration
    print("\n3. Checking environment configuration...")
    env_path = base_dir / '.env'
    env_exists = env_path.exists()
    check_mark(env_exists, ".env file exists")
    
    if env_exists:
        try:
            from dotenv import load_dotenv
            import os
            load_dotenv(env_path)
            
            comet_api_key = os.getenv('COMET_API_KEY')
            comet_project = os.getenv('COMET_PROJECT_NAME')
            comet_workspace = os.getenv('COMET_WORKSPACE')
            
            has_comet = all([comet_api_key, comet_project, comet_workspace])
            check_mark(has_comet, "Comet credentials configured")
            
            kaggle_username = os.getenv('KAGGLE_USERNAME')
            kaggle_key = os.getenv('KAGGLE_KEY')
            has_kaggle = all([kaggle_username, kaggle_key])
            check_mark(has_kaggle, "Kaggle credentials configured")
        except ImportError:
            print("  [!] Warning: python-dotenv not installed. Install with: pip install python-dotenv")
        except Exception as e:
            print(f"  [✗] Error reading .env: {e}")
            all_checks_passed = False
    else:
        print("  [!] Warning: .env not found. Comet logging will be disabled.")
        print("      Copy .env.example to .env and add your credentials.")
    
    # Check 4: Data files
    print("\n4. Checking data files...")
    data_dir = base_dir / 'dataset'
    train_csv = data_dir / 'train.csv'
    train_csv_exists = train_csv.exists()
    all_checks_passed &= check_mark(train_csv_exists, "train.csv exists")
    
    train_dir = data_dir / 'train'
    train_dir_exists = train_dir.exists()
    all_checks_passed &= check_mark(train_dir_exists, "train/ directory exists")
    
    if train_dir_exists:
        num_images = len(list(train_dir.glob('*.jpg')))
        check_mark(num_images > 0, f"Training images found ({num_images})")
    
    # Check 5: SAM3 availability
    print("\n5. Checking SAM3...")
    sam3_dir = base_dir.parent.parent / 'sam3'
    sam3_exists = sam3_dir.exists()
    all_checks_passed &= check_mark(sam3_exists, "sam3/ directory exists")
    
    if sam3_exists:
        sam3_init = sam3_dir / 'sam3' / '__init__.py'
        check_mark(sam3_init.exists(), "SAM3 module is importable")
    
    # Check 6: Python dependencies
    print("\n6. Checking Python dependencies...")
    try:
        import torch
        check_mark(True, f"PyTorch installed (version {torch.__version__})")
        has_cuda = torch.cuda.is_available()
        check_mark(has_cuda, f"CUDA available: {has_cuda}")
        if has_cuda:
            print(f"      GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        all_checks_passed &= check_mark(False, "PyTorch installed")
    
    try:
        import pandas
        check_mark(True, "pandas installed")
    except ImportError:
        all_checks_passed &= check_mark(False, "pandas installed")
    
    try:
        import sklearn
        check_mark(True, "scikit-learn installed")
    except ImportError:
        all_checks_passed &= check_mark(False, "scikit-learn installed")
    
    try:
        import comet_ml
        check_mark(True, "comet_ml installed")
    except ImportError:
        print("  [!] Warning: comet_ml not installed. Install with: pip install comet-ml")
    
    # Check 7: Feature extraction status
    print("\n7. Checking feature extraction status...")
    metadata_file = base_dir / 'cached_features' / 'train_features_metadata.csv'
    features_extracted = metadata_file.exists()
    check_mark(features_extracted, "Features already extracted")
    
    if not features_extracted:
        print("      Note: Run 'python scripts/extract_features.py' to extract features")
    else:
        import pandas as pd
        df = pd.read_csv(metadata_file)
        print(f"      Found {len(df)} cached feature files")
    
    # Summary
    print("\n" + "="*60)
    if all_checks_passed:
        print("✓ All critical checks passed!")
        if features_extracted:
            print("\nYou can now run training:")
            print("  python main.py")
        else:
            print("\nNext step: Extract features")
            print("  python scripts/extract_features.py")
    else:
        print("✗ Some checks failed. Please fix the issues above.")
        sys.exit(1)
    print("="*60)

if __name__ == '__main__':
    main()

