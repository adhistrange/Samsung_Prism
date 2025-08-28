"""
Training Engine
Handles LoRA training loop, optimization, and evaluation
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Union, Any, List, Tuple
import math
import json
import os

import torch
from torch.utils.data import DataLoader
import transformers
from transformers import (
    Trainer,
    TrainingArguments,
    TrainerCallback,
    TrainerState,
    TrainerControl
)
from peft import PeftModel

from .model_loader import ModelLoader
from ..config import LoRAConfig
from ..data import DataCollator, TextDataset

logger = logging.getLogger(__name__)

class TrainCallback(TrainerCallback):
    """Custom callback for training metrics and checkpointing"""
    
    def __init__(self, save_path: Path):
        self.save_path = Path(save_path)
        self.metrics_file = self.save_path / "training_metrics.jsonl"
        self.best_loss = float('inf')
        
        # Create metrics file
        self.save_path.mkdir(parents=True, exist_ok=True)
        if not self.metrics_file.exists():
            self.metrics_file.touch()
    
    def on_log(self, args, state: TrainerState, control: TrainerControl, logs: Dict[str, float], **kwargs):
        """Log metrics after each logging step"""
        # Add step number if not present
        if 'step' not in logs:
            logs['step'] = state.global_step
            
        # Write to metrics file
        with open(self.metrics_file, 'a') as f:
            f.write(json.dumps(logs) + '\n')
        
        # Save best model
        if 'loss' in logs and logs['loss'] < self.best_loss:
            self.best_loss = logs['loss']
            # Signal to save
            control.should_save = True
    
    def on_save(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """Save best model and optimizer state"""
        logger.info(f"Saving model at step {state.global_step} with loss {self.best_loss:.4f}")

class LoRATrainer:
    """Handles LoRA adapter training"""
    
    def __init__(
        self,
        model_loader: ModelLoader,
        config: LoRAConfig,
        output_dir: Union[str, Path],
        device: Optional[str] = None
    ):
        self.model_loader = model_loader
        self.config = config
        self.output_dir = Path(output_dir)
        self.device = device or model_loader.device
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        config_path = self.output_dir / "lora_config.json"
        self.config.save(config_path)
        
        self.trainer = None
    
    def _prepare_training_args(self) -> TrainingArguments:
        """Prepare HuggingFace trainer arguments"""
        return TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=None,  # Use max_steps instead
            max_steps=self.config.max_steps,
            per_device_train_batch_size=self.config.train_batch_size,
            per_device_eval_batch_size=self.config.eval_batch_size,
            warmup_steps=self.config.warmup_steps,
            weight_decay=0.01,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            evaluation_strategy="steps",
            eval_steps=self.config.save_steps,
            save_total_limit=3,  # Keep only last 3 checkpoints
            learning_rate=self.config.learning_rate,
            fp16=True if self.device == "cuda" else False,
            gradient_accumulation_steps=1,
            gradient_checkpointing=True,
            report_to="none",  # Disable wandb etc
            remove_unused_columns=False,  # Important for custom datasets
            no_cuda=self.device == "cpu"
        )
    
    def train(
        self,
        train_dataset: TextDataset,
        eval_dataset: Optional[TextDataset] = None,
        resume_from: Optional[Union[str, Path]] = None
    ):
        """Run training loop
        
        Args:
            train_dataset: Training dataset
            eval_dataset: Optional evaluation dataset
            resume_from: Optional checkpoint to resume from
        """
        logger.info("Preparing for training...")
        
        # Setup data collator
        data_collator = DataCollator(
            tokenizer=self.model_loader.tokenizer,
            max_length=train_dataset.max_length,
            padding=True
        )
        
        # Initialize trainer
        training_args = self._prepare_training_args()
        
        self.trainer = Trainer(
            model=self.model_loader.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            callbacks=[TrainCallback(self.output_dir)]
        )
        
        # Resume training if checkpoint provided
        if resume_from:
            logger.info(f"Resuming training from {resume_from}")
            self.trainer.train(resume_from_checkpoint=resume_from)
        else:
            logger.info("Starting training from scratch")
            self.trainer.train()
        
        # Save final model
        self._save_adapter()
        
        logger.info("Training completed!")
    
    def _save_adapter(self):
        """Save LoRA adapter weights and config"""
        if not isinstance(self.model_loader.model, PeftModel):
            raise ValueError("Model must have LoRA adapter applied")
        
        adapter_path = self.output_dir / "adapter"
        self.model_loader.save_adapter(
            adapter_path,
            safe_serialization=True
        )
        
        logger.info(f"Saved final adapter to {adapter_path}")
    
    def evaluate(
        self,
        eval_dataset: TextDataset,
        metric_key_prefix: str = "eval"
    ) -> Dict[str, float]:
        """Run evaluation on dataset
        
        Args:
            eval_dataset: Evaluation dataset
            metric_key_prefix: Prefix for metric names
            
        Returns:
            Dictionary of evaluation metrics
        """
        if self.trainer is None:
            raise ValueError("Must train model before evaluation")
            
        logger.info("Running evaluation...")
        metrics = self.trainer.evaluate(
            eval_dataset=eval_dataset,
            metric_key_prefix=metric_key_prefix
        )
        
        # Log metrics
        logger.info("Evaluation Results:")
        for key, value in metrics.items():
            logger.info(f"  {key}: {value:.4f}")
            
        # Save metrics
        metrics_file = self.output_dir / f"{metric_key_prefix}_results.json"
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
            
        return metrics
    
    def get_training_metrics(self) -> List[Dict[str, float]]:
        """Get training metrics history"""
        metrics_file = self.output_dir / "training_metrics.jsonl"
        if not metrics_file.exists():
            return []
            
        metrics = []
        with open(metrics_file) as f:
            for line in f:
                metrics.append(json.loads(line.strip()))
                
        return metrics
    
    def plot_training_metrics(
        self,
        save_path: Optional[Union[str, Path]] = None
    ):
        """Plot training metrics
        
        Args:
            save_path: Optional path to save plot
        """
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
        except ImportError:
            logger.warning("matplotlib and pandas required for plotting")
            return
            
        metrics = self.get_training_metrics()
        if not metrics:
            logger.warning("No training metrics found")
            return
            
        # Convert to dataframe
        df = pd.DataFrame(metrics)
        
        # Create plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # Plot loss
        if 'loss' in df.columns:
            ax1.plot(df['step'], df['loss'], label='Training Loss')
            if 'eval_loss' in df.columns:
                ax1.plot(df['step'], df['eval_loss'], label='Eval Loss')
            ax1.set_xlabel('Steps')
            ax1.set_ylabel('Loss')
            ax1.legend()
            ax1.grid(True)
            
        # Plot learning rate
        if 'learning_rate' in df.columns:
            ax2.plot(df['step'], df['learning_rate'], label='Learning Rate')
            ax2.set_xlabel('Steps')
            ax2.set_ylabel('Learning Rate')
            ax2.legend()
            ax2.grid(True)
            
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()
