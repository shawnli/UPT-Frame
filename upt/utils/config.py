"""
Configuration management for UPT-Frame.
"""

import yaml
from typing import Dict, Any, Optional
from pathlib import Path
from dataclasses import dataclass, field, asdict


@dataclass
class TrainingConfig:
    """Configuration for training."""
    
    # Model settings
    model_name: str = "Qwen2.5-Math-7B"
    model_path: Optional[str] = None
    
    # Data settings
    train_data_path: str = "data/train.parquet"
    val_data_path: Optional[str] = None
    train_batch_size: int = 128
    val_batch_size: int = 512
    max_prompt_length: int = 1024
    max_response_length: int = 8192
    
    # Training settings
    learning_rate: float = 5e-6
    num_epochs: int = 3
    total_steps: int = 500
    warmup_steps: int = 50
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    
    # Loss settings
    loss_type: str = "hybrid"  # "sft", "ppo", "hybrid"
    sft_loss_coef: float = 1.0
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    
    # Advantage estimation
    advantage_estimator: str = "grpo"  # "grpo", "gae"
    use_std_normalization: bool = True
    
    # Logging and checkpointing
    log_interval: int = 10
    eval_interval: int = 50
    save_interval: int = 100
    output_dir: str = "outputs"
    experiment_name: str = "upt_experiment"
    
    # Distributed training
    use_distributed: bool = False
    world_size: int = 1
    local_rank: int = 0
    
    # Mixed precision
    use_fp16: bool = False
    use_bf16: bool = False
    
    # Other
    seed: int = 42
    num_workers: int = 4


@dataclass
class ModelConfig:
    """Configuration for model."""
    
    name: str = "Qwen2.5-Math-7B"
    path: Optional[str] = None
    use_flash_attention: bool = True
    gradient_checkpointing: bool = True
    
    # FSDP settings
    use_fsdp: bool = False
    fsdp_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DataConfig:
    """Configuration for data."""
    
    train_path: str = "data/train.parquet"
    val_path: Optional[str] = None
    max_prompt_length: int = 1024
    max_response_length: int = 8192
    shuffle: bool = True
    num_workers: int = 4


class ConfigManager:
    """
    Manager for loading and saving configurations.
    """
    
    @staticmethod
    def load_from_yaml(path: str) -> Dict[str, Any]:
        """
        Load configuration from a YAML file.
        
        Args:
            path: Path to the YAML file.
            
        Returns:
            Configuration dictionary.
        """
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    @staticmethod
    def save_to_yaml(config: Dict[str, Any], path: str):
        """
        Save configuration to a YAML file.
        
        Args:
            config: Configuration dictionary.
            path: Path to save the YAML file.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    @staticmethod
    def from_dataclass(config_obj) -> Dict[str, Any]:
        """
        Convert a dataclass to a dictionary.
        
        Args:
            config_obj: Dataclass instance.
            
        Returns:
            Configuration dictionary.
        """
        return asdict(config_obj)
    
    @staticmethod
    def to_dataclass(config_dict: Dict[str, Any], config_class):
        """
        Convert a dictionary to a dataclass.
        
        Args:
            config_dict: Configuration dictionary.
            config_class: Dataclass type.
            
        Returns:
            Dataclass instance.
        """
        return config_class(**config_dict)
    
    @staticmethod
    def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge two configurations, with override_config taking precedence.
        
        Args:
            base_config: Base configuration.
            override_config: Override configuration.
            
        Returns:
            Merged configuration.
        """
        merged = base_config.copy()
        for key, value in override_config.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = ConfigManager.merge_configs(merged[key], value)
            else:
                merged[key] = value
        return merged

