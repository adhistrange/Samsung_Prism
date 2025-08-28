"""Model evaluation utilities"""
import logging
from typing import Dict, Any, Optional
import torch
from torch.utils.data import DataLoader
import numpy as np

from .model_loader import ModelLoader
from ..data import TextDataset

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Evaluates model performance on text generation tasks"""
    
    def __init__(
        self,
        model_loader: ModelLoader,
        metrics: Optional[list] = None
    ):
        self.model_loader = model_loader
        self.metrics = metrics or ["perplexity", "loss"]
        
    def evaluate(
        self,
        eval_dataset: TextDataset,
        batch_size: int = 4,
        max_length: int = 512
    ) -> Dict[str, float]:
        """Evaluate model on dataset
        
        Args:
            eval_dataset: Evaluation dataset
            batch_size: Batch size for evaluation
            max_length: Maximum sequence length
            
        Returns:
            Dictionary of metric scores
        """
        self.model_loader.model.eval()
        device = self.model_loader.device
        
        # Setup data loader
        dataloader = DataLoader(
            eval_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        
        metrics = {}
        total_loss = 0
        num_batches = 0
        
        # Evaluate
        logger.info("Starting evaluation...")
        with torch.no_grad():
            for batch in dataloader:
                # Move batch to device
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                
                # Forward pass
                outputs = self.model_loader.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                total_loss += loss.item()
                num_batches += 1
                
        # Calculate metrics
        metrics["loss"] = total_loss / num_batches
        
        if "perplexity" in self.metrics:
            metrics["perplexity"] = np.exp(metrics["loss"])
            
        logger.info("Evaluation completed")
        for name, value in metrics.items():
            logger.info(f"{name}: {value:.4f}")
            
        return metrics
    
    def generate_samples(
        self,
        prompts: list,
        max_length: int = 512,
        num_return_sequences: int = 1,
        **kwargs
    ) -> list:
        """Generate text samples for qualitative evaluation
        
        Args:
            prompts: List of input prompts
            max_length: Maximum sequence length
            num_return_sequences: Number of sequences to generate per prompt
            **kwargs: Additional generation parameters
            
        Returns:
            List of generated sequences
        """
        self.model_loader.model.eval()
        device = self.model_loader.device
        
        generated = []
        for prompt in prompts:
            # Tokenize
            inputs = self.model_loader.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length
            ).to(device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model_loader.model.generate(
                    **inputs,
                    max_length=max_length,
                    num_return_sequences=num_return_sequences,
                    pad_token_id=self.model_loader.tokenizer.pad_token_id,
                    **kwargs
                )
                
            # Decode
            sequences = []
            for output in outputs:
                text = self.model_loader.tokenizer.decode(
                    output[inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )
                sequences.append(text.strip())
                
            generated.append(sequences)
            
        return generated
