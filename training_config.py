"""Trainer Configuration"""
from dataclasses import dataclass

@dataclass
class TrainingConfig:
    """Training configuration for PocketLoRA++"""
    learning_rate: float = 3e-4
    num_train_epochs: int = 3
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    warmup_steps: int = 0
    weight_decay: float = 0.01
    logging_steps: int = 10
    save_steps: int = 100
    evaluation_strategy: str = "steps"
    eval_steps: int = 100
    save_total_limit: int = 3
    fp16: bool = False
