"""
Training utilities and helper functions
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from comet_ml import Experiment

# Load .env file from project root
load_dotenv(Path(__file__).parent.parent / '.env')


def get_comet_config():
    """
    Get Comet ML configuration from environment variables.
    
    Returns:
        Dictionary with Comet config or None if not configured
    """
    api_key = os.getenv('COMET_API_KEY')
    project_name = os.getenv('COMET_PROJECT_NAME')
    workspace = os.getenv('COMET_WORKSPACE')
    
    if api_key and project_name and workspace:
        return {
            'api_key': api_key,
            'project_name': project_name,
            'workspace': workspace
        }
    return None


def get_kaggle_config():
    """
    Get Kaggle configuration from environment variables.
    
    Returns:
        Dictionary with Kaggle config or None if not configured
    """
    username = os.getenv('KAGGLE_USERNAME')
    key = os.getenv('KAGGLE_KEY')
    
    if username and key:
        return {
            'username': username,
            'key': key
        }
    return None


def setup_comet_logger(disabled=False):
    """
    Setup Comet ML experiment logger.
    
    Args:
        disabled: Whether to disable Comet logging
        
    Returns:
        Comet Experiment object or None
    """
    if disabled:
        print("Comet logging disabled")
        return None
    
    config = get_comet_config()
    
    if config:
        try:
            experiment = Experiment(
                api_key=config['api_key'],
                project_name=config['project_name'],
                workspace=config['workspace']
            )
            print("Comet logging enabled")
            return experiment
        except Exception as e:
            print(f"Warning: Failed to initialize Comet: {e}")
            return None
    else:
        print("Warning: Comet not configured. Set COMET_API_KEY, COMET_PROJECT_NAME, COMET_WORKSPACE in .env")
        return None


def print_config(config):
    """
    Pretty print configuration.
    
    Args:
        config: Configuration dictionary
    """
    print("\n" + "="*60)
    print("Configuration:")
    print("="*60)
    for key, value in config.items():
        print(f"  {key:.<30} {value}")
    print("="*60 + "\n")


def check_metadata_file(metadata_path):
    """
    Check if metadata file exists and provide helpful error message.
    
    Args:
        metadata_path: Path to metadata CSV file
        
    Returns:
        True if file exists, False otherwise
    """
    metadata_path = Path(metadata_path)
    
    if not metadata_path.exists():
        print(f"\n{'='*60}")
        print("ERROR: Metadata file not found!")
        print(f"{'='*60}")
        print(f"Expected: {metadata_path}")
        print("\nPlease run the feature extraction script first:")
        print("  python scripts/extract_features.py")
        print(f"{'='*60}\n")
        return False
    
    return True

