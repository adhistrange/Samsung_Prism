"""
LoRA Configuration Module
Defines configuration dataclass for LoRA hyperparameters and training settings
"""

from dataclasses import dataclass, field
from typing import List, Optional, Union, Dict, Any
from pathlib import Path
import json

@dataclass
class LoRAConfig:
    """Configuration for LoRA adapter fine-tuning
    
    Args:
        r: LoRA rank dimension
        alpha: LoRA alpha scaling factor
        dropout: Dropout probability for LoRA layers
        bias: Whether to add bias to linear layers
        target_modules: List of module names to apply LoRA to
        task_type: Type of task for PEFT
        modules_to_save: List of modules to save additionally
        init_lora_weights: Whether to initialize LoRA weights
    """
    
    r: int = 8
    alpha: int = 16
    dropout: float = 0.1
    bias: str = "none"
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    task_type: str = "CAUSAL_LM"
    modules_to_save: Optional[List[str]] = None
    init_lora_weights: bool = True
    
    # Training settings
    learning_rate: float = 3e-4
    train_batch_size: int = 8
    eval_batch_size: int = 8
    max_steps: int = 1000
    warmup_steps: int = 100
    save_steps: int = 100
    logging_steps: int = 10
    
    def __post_init__(self):
        """Validate configuration after initialization"""
        if self.alpha < 1:
            raise ValueError("Alpha must be >= 1")
        if self.r < 1:
            raise ValueError("Rank (r) must be >= 1")
        if not 0 <= self.dropout <= 1:
            raise ValueError("Dropout must be between 0 and 1")
        if not self.target_modules:
            raise ValueError("Must specify at least one target module")
    
    def dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            "r": self.r,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "bias": self.bias,
            "target_modules": self.target_modules,
            "task_type": self.task_type,
            "modules_to_save": self.modules_to_save,
            "init_lora_weights": self.init_lora_weights,
            "learning_rate": self.learning_rate,
            "train_batch_size": self.train_batch_size,
            "eval_batch_size": self.eval_batch_size,
            "max_steps": self.max_steps,
            "warmup_steps": self.warmup_steps,
            "save_steps": self.save_steps,
            "logging_steps": self.logging_steps
        }
    
    def save(self, path: Union[str, Path]):
        """Save config to JSON file"""
        path = Path(path)
        with open(path, 'w') as f:
            json.dump(self.dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'LoRAConfig':
        """Load config from JSON file"""
        path = Path(path)
        with open(path) as f:
            config = json.load(f)
        return cls(**config)
    
    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> 'LoRAConfig':
        """Create config from dictionary"""
        return cls(**config)
    
    def __str__(self) -> str:
        """String representation of config"""
        config_str = ["LoRA Configuration:"]
        for key, value in self.dict().items():
            config_str.append(f"  {key}: {value}")
        return "\n".join(config_str)
    
    @staticmethod
    def get_default_target_modules(model_type: str) -> List[str]:
        """Get default target modules for common model architectures"""
        defaults = {
            "gpt2": ["c_attn"],
            "opt": ["q_proj", "v_proj"],
            "llama": ["q_proj", "v_proj"],
            "mistral": ["q_proj", "v_proj", "k_proj", "o_proj"],
            "phi": ["q_proj", "v_proj", "k_proj", "o_proj"],
            "bloom": ["query_key_value"],
            "gpt_neox": ["query_key_value"],
            "rwkv": ["key", "value"],
        }
        return defaults.get(model_type.lower(), ["query", "value"])
