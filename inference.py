"""
Inference module for using trained LoRA adapters
"""

import logging
from pathlib import Path
from typing import List, Optional, Union, Dict, Any
import json
import torch
from transformers import GenerationConfig, TextStreamer

from .model_loader import ModelLoader
from ..config import LoRAConfig

logger = logging.getLogger(__name__)

class LoRAInference:
    """Inference class for using trained LoRA adapters
    
    Features:
    - Load and switch between multiple adapters
    - Batched inference
    - Streaming generation
    - Custom generation configs
    """
    
    def __init__(
        self,
        model_loader: ModelLoader,
        adapter_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None
    ):
        self.model_loader = model_loader
        self.device = device or model_loader.device
        
        # Load adapter if provided
        if adapter_path:
            self.load_adapter(adapter_path)
        
        # Default generation config
        self.generation_config = self._default_generation_config()
    
    def _default_generation_config(self) -> GenerationConfig:
        """Get default generation configuration"""
        return GenerationConfig(
            max_new_tokens=128,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            pad_token_id=self.model_loader.tokenizer.pad_token_id,
            eos_token_id=self.model_loader.tokenizer.eos_token_id,
        )
    
    def load_adapter(
        self,
        adapter_path: Union[str, Path],
        adapter_name: Optional[str] = None
    ):
        """Load a trained LoRA adapter"""
        self.model_loader.load_adapter(adapter_path, adapter_name)
        logger.info(f"Loaded adapter from {adapter_path}")
    
    def generate(
        self,
        prompts: Union[str, List[str]],
        generation_config: Optional[GenerationConfig] = None,
        batch_size: int = 1,
        stream: bool = False,
        **kwargs
    ) -> Union[List[str], str]:
        """Generate text completions
        
        Args:
            prompts: Input prompt or list of prompts
            generation_config: Optional generation config
            batch_size: Batch size for generation
            stream: Whether to stream output tokens
            **kwargs: Additional generation arguments
            
        Returns:
            Generated text(s)
        """
        # Handle single prompt
        single_prompt = isinstance(prompts, str)
        if single_prompt:
            prompts = [prompts]
            
        # Use provided or default config
        config = generation_config or self.generation_config
        
        # Update config with kwargs
        for k, v in kwargs.items():
            setattr(config, k, v)
            
        # Setup streamer if needed
        streamer = TextStreamer(self.model_loader.tokenizer) if stream else None
        
        generated_texts = []
        
        # Generate in batches
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            
            # Tokenize
            inputs = self.model_loader.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(self.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model_loader.model.generate(
                    **inputs,
                    generation_config=config,
                    streamer=streamer
                )
            
            # Decode
            generated = self.model_loader.tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True
            )
            
            generated_texts.extend(generated)
            
        return generated_texts[0] if single_prompt else generated_texts
    
    def chat(
        self,
        history: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        generation_config: Optional[GenerationConfig] = None,
        stream: bool = True
    ) -> str:
        """Chat completion with conversation history
        
        Args:
            history: List of message dicts with 'role' and 'content'
            system_prompt: Optional system prompt
            generation_config: Optional generation config
            stream: Whether to stream output
            
        Returns:
            Generated assistant response
        """
        # Format conversation
        messages = []
        
        if system_prompt:
            messages.append(f"System: {system_prompt}\n")
            
        for msg in history:
            role = msg['role']
            content = msg['content']
            
            if role == 'user':
                messages.append(f"User: {content}\n")
            elif role == 'assistant':  
                messages.append(f"Assistant: {content}\n")
            elif role == 'system':
                messages.append(f"System: {content}\n")
                
        messages.append("Assistant: ")
        prompt = "".join(messages)
        
        # Generate response
        response = self.generate(
            prompt,
            generation_config=generation_config,
            stream=stream
        )
        
        return response
    
    def embed_text(
        self,
        texts: Union[str, List[str]],
        pooling: str = 'mean',
        normalize: bool = True,
        batch_size: int = 8
    ) -> torch.Tensor:
        """Get text embeddings
        
        Args:
            texts: Input text(s)
            pooling: Pooling strategy ('mean', 'cls', or 'last')
            normalize: Whether to L2 normalize embeddings
            batch_size: Batch size for embedding
            
        Returns:
            Text embeddings (batch_size x hidden_dim)
        """
        single_text = isinstance(texts, str)
        if single_text:
            texts = [texts]
            
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize
            inputs = self.model_loader.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(self.device)
            
            # Get hidden states
            with torch.no_grad():
                outputs = self.model_loader.model(
                    **inputs,
                    output_hidden_states=True
                )
                
            hidden_states = outputs.hidden_states[-1]  # Last layer
            attention_mask = inputs['attention_mask']
            
            # Pool embeddings
            if pooling == 'cls':
                embeddings = hidden_states[:, 0]  # CLS token
            elif pooling == 'last':
                last_token = attention_mask.sum(1) - 1
                embeddings = hidden_states[torch.arange(hidden_states.size(0)), last_token]
            else:  # mean pooling
                mask = attention_mask.unsqueeze(-1)
                embeddings = (hidden_states * mask).sum(1) / mask.sum(1)
                
            # Normalize
            if normalize:
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
                
            all_embeddings.append(embeddings)
            
        # Concatenate batches
        embeddings = torch.cat(all_embeddings, dim=0)
        
        return embeddings[0] if single_text else embeddings
    
    def save_generation_config(self, path: Union[str, Path]):
        """Save generation config"""
        path = Path(path)
        
        with open(path, 'w') as f:
            json.dump(self.generation_config.to_dict(), f, indent=2)
            
        logger.info(f"Saved generation config to {path}")
    
    def load_generation_config(self, path: Union[str, Path]):
        """Load generation config"""
        path = Path(path)
        
        with open(path) as f:
            config = json.load(f)
            
        self.generation_config = GenerationConfig(**config)
        logger.info(f"Loaded generation config from {path}")
    
    @property
    def adapter_name(self) -> Optional[str]:
        """Get name of loaded adapter"""
        if not hasattr(self.model_loader.model, 'active_adapter'):
            return None
        return self.model_loader.model.active_adapter
