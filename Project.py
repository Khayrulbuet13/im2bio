from dataclasses import dataclass
from pathlib import Path


@dataclass
class Project:
    """
    This class represents our biomass prediction project. 
    It stores useful information about the structure, e.g. paths.
    """
    base_dir: Path = Path(__file__).parents[0]
    # Dataset is inside biomass_prediction folder
    data_dir: Path = None
    checkpoint_dir: Path = None
    logs_dir: Path = None
    # Cached features stored inside dataset folder
    cached_features_dir: Path = None
    sam3_dir: Path = None

    def __post_init__(self):
        # Initialize paths
        if self.data_dir is None:
            self.data_dir = self.base_dir / 'dataset'
        if self.checkpoint_dir is None:
            self.checkpoint_dir = self.base_dir / 'checkpoint'
        if self.logs_dir is None:
            self.logs_dir = self.base_dir / 'logs'
        if self.cached_features_dir is None:
            self.cached_features_dir = self.data_dir / 'cached_features'
        if self.sam3_dir is None:
            self.sam3_dir = Path(__file__).parents[1] / 'sam3'
        
        # create the directories if they don't exist
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.logs_dir.mkdir(exist_ok=True)
        self.cached_features_dir.mkdir(exist_ok=True, parents=True)

