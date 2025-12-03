"""
CometArtifactLogger - PyTorch Lightning callback for logging code and config artifacts to Comet
"""
import subprocess
from pathlib import Path
from datetime import datetime
import json
import csv

import pytorch_lightning as pl
from pytorch_lightning.loggers import CometLogger

from utils import get_git_hash


def get_git_diff(cwd: Path = None):
    """Get the current git diff (uncommitted changes)"""
    try:
        return subprocess.check_output(
            ['git', 'diff', '--no-color'],
            stderr=subprocess.DEVNULL,
            cwd=cwd
        ).decode('utf-8', errors='replace')
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ''


class CometArtifactLogger(pl.Callback):
    """
    Callback to log code, config, and model artifacts to Comet ML.
    
    This callback:
    - Logs source code files (models/, losses/, data/, metrics/)
    - Logs the full resolved configuration as YAML
    - Logs git hash and uncommitted changes
    - Logs model architecture summary
    - Updates local experiment registry with Comet experiment key
    """
    
    def __init__(
        self,
        exp_id: str,
        config: dict,
        exp_dir: Path,
        project=None,
        code_dirs: list = None
    ):
        """
        Args:
            exp_id: Experiment identifier (e.g., 'exp001')
            config: Full resolved configuration dictionary
            exp_dir: Path to experiment directory for saving local artifacts
            project: Project instance for paths
            code_dirs: List of directories to log as code (defaults to models/, losses/, data/, metrics/)
        """
        super().__init__()
        self.exp_id = exp_id
        self.config = config
        self.exp_dir = Path(exp_dir)
        
        # Use Project for paths
        if project is None:
            from Project import Project
            project = Project()
        self.project = project
        
        self.code_dirs = code_dirs or ['models', 'losses', 'data', 'metrics', 'callbacks']
        
        self.git_hash = get_git_hash(self.project.base_dir)
        self.comet_experiment_key = None
        
    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called at the start of training - log initial artifacts"""
        logger = trainer.logger
        
        if not isinstance(logger, CometLogger):
            print("Warning: CometArtifactLogger requires CometLogger. Skipping artifact logging.")
            return
        
        experiment = logger.experiment
        self.comet_experiment_key = experiment.get_key()
        
        # Log experiment ID as a tag
        experiment.add_tag(self.exp_id)
        experiment.add_tag(f"git:{self.git_hash}")
        
        # Log git info
        experiment.log_parameter("git_hash", self.git_hash)
        experiment.log_parameter("exp_id", self.exp_id)
        
        # Log git diff if any uncommitted changes
        git_diff = get_git_diff(self.project.base_dir)
        if git_diff:
            experiment.log_text(git_diff, metadata={"name": "git_diff.patch"})
        
        # Log configuration as YAML
        self._log_config(experiment)
        
        # Log source code files
        self._log_code_files(experiment)
        
        # Log model architecture
        self._log_model_summary(experiment, pl_module)
        
        # Save config locally
        self._save_local_config()
        
        print(f"Comet artifacts logged for experiment {self.exp_id}")
        print(f"Comet experiment key: {self.comet_experiment_key}")
    
    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called at the end of training - update registry"""
        # Get best validation score
        best_val_r2 = None
        if trainer.checkpoint_callback and hasattr(trainer.checkpoint_callback, 'best_model_score'):
            score = trainer.checkpoint_callback.best_model_score
            if score is not None:
                best_val_r2 = score.item() if hasattr(score, 'item') else float(score)
        
        # Update local registry
        self._update_registry(best_val_r2)
        
        # Log final metrics to Comet
        logger = trainer.logger
        if isinstance(logger, CometLogger) and best_val_r2 is not None:
            logger.experiment.log_metric("final_best_val_r2", best_val_r2)
    
    def _log_config(self, experiment):
        """Log configuration to Comet"""
        import yaml
        
        config_yaml = yaml.dump(self.config, default_flow_style=False, sort_keys=False)
        experiment.log_text(config_yaml, metadata={"name": "config.yaml"})
        
        # Also log as parameters for easy filtering
        def flatten_dict(d, parent_key='', sep='.'):
            items = []
            for k, v in d.items():
                new_key = f"{parent_key}{sep}{k}" if parent_key else k
                if isinstance(v, dict):
                    items.extend(flatten_dict(v, new_key, sep=sep).items())
                else:
                    items.append((new_key, v))
            return dict(items)
        
        flat_config = flatten_dict(self.config)
        for key, value in flat_config.items():
            if isinstance(value, (int, float, str, bool)) or value is None:
                experiment.log_parameter(key, value)
    
    def _log_code_files(self, experiment):
        """Log source code files to Comet"""
        for code_dir in self.code_dirs:
            dir_path = self.project.base_dir / code_dir
            if not dir_path.exists():
                continue
            
            for py_file in dir_path.glob("**/*.py"):
                if '__pycache__' in str(py_file):
                    continue
                
                try:
                    relative_path = py_file.relative_to(self.project.base_dir)
                    experiment.log_code(str(py_file), file_name=str(relative_path))
                except Exception as e:
                    print(f"Warning: Could not log {py_file}: {e}")
        
        # Also log main.py and Project.py if they exist
        for script in ['main.py', 'Project.py', 'utils.py']:
            script_path = self.project.base_dir / script
            if script_path.exists():
                try:
                    experiment.log_code(str(script_path), file_name=script)
                except Exception as e:
                    print(f"Warning: Could not log {script}: {e}")
    
    def _log_model_summary(self, experiment, pl_module: pl.LightningModule):
        """Log model architecture summary"""
        try:
            from torchinfo import summary
            
            # Get input shape from config
            input_dim = self.config.get('model', {}).get('input_dim', (3, 256))
            if isinstance(input_dim, tuple):
                input_size = (1, *input_dim)  # Add batch dimension
            else:
                input_size = (1, input_dim)
            
            model_summary = str(summary(pl_module.model, input_size=input_size, verbose=0))
            experiment.log_text(model_summary, metadata={"name": "model_summary.txt"})
        except ImportError:
            # torchinfo not installed, use basic summary
            model_summary = str(pl_module.model)
            experiment.log_text(model_summary, metadata={"name": "model_architecture.txt"})
        except Exception as e:
            print(f"Warning: Could not log model summary: {e}")
            model_summary = str(pl_module.model)
            experiment.log_text(model_summary, metadata={"name": "model_architecture.txt"})
        
        # Save locally too
        with open(self.exp_dir / "model_summary.txt", 'w') as f:
            f.write(model_summary)
    
    def _save_local_config(self):
        """Save resolved config to experiment directory"""
        import yaml
        
        config_path = self.exp_dir / "config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
        
        # Also save metadata
        metadata = {
            "exp_id": self.exp_id,
            "git_hash": self.git_hash,
            "comet_key": self.comet_experiment_key,
            "date": datetime.now().isoformat(),
        }
        
        metadata_path = self.exp_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _update_registry(self, best_val_r2: float = None):
        """Update the local experiment registry CSV"""
        registry_path = self.project.experiments_dir / "registry.csv"
        
        # Read existing registry
        rows = []
        fieldnames = [
            'exp_id', 'date', 'git_hash', 'config_file', 
            'model_type', 'encoder', 'best_val_r2', 'best_ckpt', 
            'submission_notebook', 'kaggle_version', 'public_lb', 'private_lb', 'notes'
        ]
        
        if registry_path.exists():
            with open(registry_path, 'r', newline='') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if reader.fieldnames:
                    fieldnames = reader.fieldnames
        
        # Find or create entry for this experiment
        exp_row = None
        for row in rows:
            if row.get('exp_id') == self.exp_id:
                exp_row = row
                break
        
        if exp_row is None:
            exp_row = {field: '' for field in fieldnames}
            exp_row['exp_id'] = self.exp_id
            rows.append(exp_row)
        
        # Update fields
        exp_row['date'] = datetime.now().strftime('%Y-%m-%d')
        exp_row['git_hash'] = self.git_hash
        
        if best_val_r2 is not None:
            exp_row['best_val_r2'] = f"{best_val_r2:.4f}"
        
        exp_row['best_ckpt'] = str(self.exp_dir / "checkpoints" / "best.ckpt")
        
        # Extract model info from config
        model_config = self.config.get('model', {})
        if model_config.get('use_attention', False):
            exp_row['model_type'] = 'AttentionBiomassRegressor'
        else:
            exp_row['model_type'] = 'BiomassRegressor'
        
        # Write back
        with open(registry_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        
        print(f"Updated experiment registry: {registry_path}")

