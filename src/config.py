"""
Configuration file for Arabic Hate Speech Detection project.
Contains all hyperparameters, paths, and settings.
"""

import os
import json
from dataclasses import dataclass

@dataclass
class Config:
    """Configuration class for the Arabic Hate Speech Detection project."""

    # Model Configuration
    model_name: str = "UBC-NLP/MARBERT"
    num_labels: int = 2  # Binary classification: hate speech or not
    max_length: int = 128

    # Training Configuration
    batch_size: int = 12
    learning_rate: float = 1e-5
    num_epochs: int = 5
    warmup_steps: int = 80
    weight_decay: float = 0.01

    # Data Configuration
    dataset_name: str = "manueltonneau/arabic-hate-speech-superset"
    train_split: str = "train"
    test_split: str = "test"
    validation_split: float = 0.1

    # Paths
    project_root: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir: str = os.path.join(project_root, "data")
    models_dir: str = os.path.join(project_root, "models")
    results_dir: str = os.path.join(project_root, "results")

    # Model saving
    model_save_path: str = os.path.join(models_dir, "marbert_hate_speech_model")
    best_model_path: str = os.path.join(models_dir, "best_marbert_model")

    # Logging
    log_file: str = os.path.join(results_dir, "training.log")
    loss_plot_path: str = os.path.join(results_dir, "loss_curve.png")
    metrics_file: str = os.path.join(results_dir, "metrics.json")

    # Training settings
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 100
    early_stopping_patience: int = 3

    # Device Configuration
    device: str = "auto"
    force_cpu: bool = False
    mixed_precision: bool = True
    dataloader_pin_memory: bool = True

    # Random seed for reproducibility
    seed: int = 42

    # Loss configuration
    loss_function: str = "ce"  # plain CrossEntropyLoss (no weights)
    use_sampler: bool = False  # no weighted sampler

    def __post_init__(self):
        """Create necessary directories after initialization."""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

    @classmethod
    def from_json(cls, config_path: str = "config.json"):
        """Load configuration from JSON file if present."""
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                config_dict = json.load(f)

            config = cls()
            for key, value in config_dict.items():
                if hasattr(config, key):
                    setattr(config, key, value)
                else:
                    print(f"Warning: Unknown configuration key '{key}' in {config_path}")

            return config
        else:
            print(f"Warning: Config file {config_path} not found, using default values")
            return cls()


# Global config instance
config = Config.from_json()
