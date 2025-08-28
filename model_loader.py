"""
PocketLoRA++ Model Loading Utilities
Handles model loading, quantization, and LoRA adapter integration
"""

import os
import logging
from typing import Tuple, Optional, Dict, Any, Union
from pathlib import Path
import json
import torch
from torch import nn
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
    prepare_model_for_kbit_training
)
import bitsandbytes as bnb
from safetensors.torch import save_file as save_safetensors

from ..config import LoRAConfig

logger = logging.getLogger(__name__)

class ModelLoader:
    """
    Handles loading and preparing models for LoRA fine-tuning
    
    Features:
    - Automatic device placement
    - 4/8-bit quantization support
    - LoRA adapter integration
    - Flash Attention when available
    - Memory-efficient gradients
    """
    
    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        trust_remote_code: bool = False
    ):
        """Initialize model loader"""
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.trust_remote_code = trust_remote_code
        
        # Track loaded components
        self.model = None
        self.tokenizer = None
        self.adapter_config = None
        
        logger.info(f"Initialized ModelLoader for {model_name} on {self.device}")
    
    def _resolve_device(self, device: str) -> str:
        """Resolve device string to actual device"""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
    
    def _prepare_model_kwargs(self, quantization: Optional[str] = None) -> Dict[str, Any]:
        """Prepare kwargs for model loading"""
        kwargs = {
            "device_map": self.device if self.device != "cpu" else None,
            "trust_remote_code": self.trust_remote_code,
        }
        
        # Add quantization config
        if quantization:
            if quantization == "4bit":
                kwargs.update({
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": torch.bfloat16,
                    "bnb_4bit_use_double_quant": True,
                })
            elif quantization == "8bit":
                kwargs.update({
                    "load_in_8bit": True,
                    "llm_int8_threshold": 6.0,
                })
        
        return kwargs
    
    def load_model(self, **kwargs) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
        """Load model and tokenizer without quantization"""
        logger.info(f"Loading model {self.model_name}")
        
        # Load tokenizer first
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code
        )
        
        # Ensure padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        model_kwargs = self._prepare_model_kwargs()
        model_kwargs.update(kwargs)
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs
        )
        
        # Move to device if needed
        if self.device != "cpu" and not kwargs.get("device_map"):
            self.model = self.model.to(self.device)
        
        logger.info(f"Model loaded successfully: {self.model.__class__.__name__}")
        return self.model, self.tokenizer
    
    def load_quantized(
        self,
        bits: int = 8,
        **kwargs
    ) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
        """Load quantized model"""
        assert bits in [4, 8], "Only 4-bit and 8-bit quantization supported"
        
        logger.info(f"Loading {bits}-bit quantized model {self.model_name}")
        
        # Prepare quantization config
        quantization = f"{bits}bit"
        model_kwargs = self._prepare_model_kwargs(quantization)
        model_kwargs.update(kwargs)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load quantized model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs
        )
        
        # Prepare for kbit training
        self.model = prepare_model_for_kbit_training(
            self.model,
            use_gradient_checkpointing=True
        )
        
        logger.info(f"Quantized model loaded successfully")
        return self.model, self.tokenizer
    
    def apply_lora_config(self, config: Union[LoRAConfig, Dict[str, Any]]) -> PeftModel:
        """Apply LoRA configuration to model"""
        if self.model is None:
            raise ValueError("Model must be loaded before applying LoRA config")
        
        # Convert dict config to LoRAConfig
        if isinstance(config, dict):
            config = LoRAConfig(**config)
        
        # Convert to PEFT LoraConfig
        peft_config = LoraConfig(
            r=config.r,
            lora_alpha=config.alpha,
            target_modules=config.target_modules,
            lora_dropout=config.dropout,
            bias=config.bias,
            task_type=config.task_type
        )
        
        # Apply LoRA
        logger.info("Applying LoRA configuration")
        self.model = get_peft_model(self.model, peft_config)
        self.adapter_config = config
        
        # Print trainable parameters
        model_size = sum(p.numel() for p in self.model.parameters())
        trainable_size = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Model size: {model_size:,} parameters")
        logger.info(f"Trainable parameters: {trainable_size:,} ({trainable_size/model_size:.2%})")
        
        return self.model
    
    def load_adapter(
        self,
        adapter_path: Union[str, Path],
        adapter_name: Optional[str] = None
    ) -> PeftModel:
        """Load trained LoRA adapter"""
        if self.model is None:
            raise ValueError("Model must be loaded before loading adapter")
            
        adapter_path = Path(adapter_path)
        
        # Load adapter config
        config_path = adapter_path / "adapter_config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Adapter config not found at {config_path}")
            
        with open(config_path) as f:
            config = json.load(f)
        
        # Convert to LoRA config
        lora_config = LoRAConfig(**config)
        
        # Apply config
        self.model = self.apply_lora_config(lora_config)
        
        # Load weights
        adapter_name = adapter_name or adapter_path.name
        
        # Check for safetensors or .bin
        weights_path = adapter_path / "adapter_model.safetensors"
        if not weights_path.exists():
            weights_path = adapter_path / "adapter_model.bin"
            
        if not weights_path.exists():
            raise FileNotFoundError(f"Adapter weights not found at {weights_path}")
        
        logger.info(f"Loading adapter weights from {weights_path}")
        self.model.load_adapter(weights_path, adapter_name)
        
        return self.model
    
    def save_adapter(
        self,
        save_path: Union[str, Path],
        adapter_name: Optional[str] = None,
        safe_serialization: bool = True
    ):
        """Save LoRA adapter weights and config"""
        if not isinstance(self.model, PeftModel):
            raise ValueError("Model must have LoRA adapter applied")
            
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save config
        config = self.adapter_config.dict() if hasattr(self.adapter_config, "dict") else self.adapter_config
        config_path = save_path / "adapter_config.json"
        
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        
        # Save weights
        if safe_serialization:
            weights_path = save_path / "adapter_model.safetensors"
            state_dict = self.model.state_dict()
            save_safetensors(state_dict, weights_path)
        else:
            weights_path = save_path / "adapter_model.bin"
            self.model.save_pretrained(save_path)
            
        logger.info(f"Saved adapter to {save_path}")
    
    def print_model_info(self):
        """Print detailed model information"""
        if self.model is None:
            logger.warning("No model loaded")
            return
            
        print("\nModel Information:")
        print("-" * 50)
        print(f"Base Model: {self.model_name}")
        print(f"Model Type: {self.model.__class__.__name__}")
        print(f"Device: {self.device}")
        
        # Size information
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"\nParameters:")
        print(f"  Total: {total_params:,}")
        print(f"  Trainable: {trainable_params:,}")
        print(f"  Frozen: {total_params - trainable_params:,}")
        
        # Memory usage
        if hasattr(self.model, "get_memory_footprint"):
            memory_bytes = self.model.get_memory_footprint()
            print(f"\nMemory Usage: {memory_bytes / 1024**2:.1f} MB")
        
        # Adapter information
        if isinstance(self.model, PeftModel):
            print("\nLoRA Configuration:")
            print(f"  Rank: {self.adapter_config.r}")
            print(f"  Alpha: {self.adapter_config.alpha}")
            print(f"  Target Modules: {', '.join(self.adapter_config.target_modules)}")
        
        print("-" * 50)
    
    @staticmethod
    def list_supported_models() -> Dict[str, Dict[str, Any]]:
        """List supported model architectures and their capabilities"""
        return {
            "gpt2": {
                "sizes": ["small", "medium", "large", "xl"],
                "quantization": ["8bit", "4bit"],
                "flash_attention": False
            },
            "opt": {
                "sizes": ["125m", "1.3b", "2.7b", "6.7b", "13b"],
                "quantization": ["8bit", "4bit"],
                "flash_attention": True
            },
            "llama": {
                "sizes": ["7b", "13b", "30b", "65b"],
                "quantization": ["8bit", "4bit"],
                "flash_attention": True
            },
            "mistral": {
                "sizes": ["7b"],
                "quantization": ["8bit", "4bit"],
                "flash_attention": True
            },
            "phi": {
                "sizes": ["1.3b", "2.7b"],
                "quantization": ["8bit", "4bit"],
                "flash_attention": True
            }
        }

if __name__ == "__main__":
    # Example usage
    loader = ModelLoader("facebook/opt-125m")
    model, tokenizer = loader.load_quantized(bits=8)
    
    config = LoRAConfig(
        r=16,
        alpha=32,
        dropout=0.1,
        target_modules=["q_proj", "v_proj"]
    )
    
    model = loader.apply_lora_config(config)
    loader.print_model_info()
