"""
Project configuration and paths for biomass prediction project.
"""
import os
from dataclasses import dataclass
from pathlib import Path

# Load .env file
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / '.env')
except ImportError:
    pass  # dotenv not installed, use environment variables directly


@dataclass
class Project:
    """
    This class represents our biomass prediction project.
    It stores useful information about the structure, e.g. paths.
    """
    base_dir: Path = Path(__file__).parent
    data_dir: Path = None
    checkpoint_dir: Path = None
    cached_features_dir: Path = None
    experiments_dir: Path = None
    configs_dir: Path = None
    submissions_dir: Path = None
    sam3_dir: Path = None

    def __post_init__(self):
        # Initialize paths
        if self.data_dir is None:
            self.data_dir = self.base_dir / 'dataset'
        if self.checkpoint_dir is None:
            self.checkpoint_dir = self.base_dir / 'checkpoint'
        if self.cached_features_dir is None:
            self.cached_features_dir = self.data_dir / 'cached_features'
        if self.experiments_dir is None:
            self.experiments_dir = self.base_dir / 'experiments'
        if self.configs_dir is None:
            self.configs_dir = self.base_dir / 'configs'
        if self.submissions_dir is None:
            self.submissions_dir = self.base_dir / 'submissions'
        if self.sam3_dir is None:
            self.sam3_dir = Path(__file__).parents[1] / 'sam3'
        
        # Create directories if they don't exist
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.cached_features_dir.mkdir(exist_ok=True, parents=True)
        self.experiments_dir.mkdir(exist_ok=True)
        self.configs_dir.mkdir(exist_ok=True)
        self.submissions_dir.mkdir(exist_ok=True)
    
    def get_experiment_dir(self, exp_folder_name: str) -> Path:
        """Get or create experiment directory"""
        exp_dir = self.experiments_dir / exp_folder_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "checkpoints").mkdir(exist_ok=True)
        (exp_dir / "predictions").mkdir(exist_ok=True)
        return exp_dir


# Singleton instance for convenience
_project = None

def get_project() -> Project:
    """Get singleton Project instance"""
    global _project
    if _project is None:
        _project = Project()
    return _project

