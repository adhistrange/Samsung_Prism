"""Knowledge patching utilities for dataset creation"""
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import json
import gzip
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

class KnowledgePatcher:
    """Handles loading and processing of knowledge patches for training"""
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer=None,
        max_length: int = 512,
        preprocessing_fn=None
    ):
        """Initialize knowledge patcher
        
        Args:
            data_path: Path to data file (.json, .jsonl, or .gz)
            tokenizer: Optional tokenizer for processing text
            max_length: Maximum sequence length
            preprocessing_fn: Optional preprocessing function
        """
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.preprocessing_fn = preprocessing_fn
        
        # Load data
        self.data = self._load_data()
        logger.info(f"Loaded {len(self.data)} knowledge patches")
        
    def _load_data(self) -> List[Dict[str, Any]]:
        """Load data from file"""
        path = self.data_path
        
        # Check file exists
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
            
        data = []
        
        # Handle different file formats
        if path.suffix == ".gz":
            opener = gzip.open
        else:
            opener = open
            
        with opener(path, "rt", encoding="utf-8") as f:
            if path.suffix in [".json"]:
                data = json.load(f)
            else:  # .jsonl
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
                        
        return data
    
    def create_dataset(
        self,
        split: str = "train",
        seed: Optional[int] = None
    ) -> Dataset:
        """Create dataset from knowledge patches
        
        Args:
            split: Dataset split (train/validation/test)
            seed: Random seed for shuffling
            
        Returns:
            Dataset for training/evaluation
        """
        from ..data import TextDataset, InstructionDataset
        
        # Check if data is instruction format
        is_instruction = all(
            isinstance(item, dict) and "instruction" in item
            for item in self.data
        )
        
        if is_instruction:
            dataset = InstructionDataset(
                instructions=self.data,
                tokenizer=self.tokenizer,
                max_length=self.max_length,
                preprocessing_fn=self.preprocessing_fn
            )
        else:
            # Extract text from data items
            texts = []
            for item in self.data:
                if isinstance(item, dict):
                    text = item.get("text", None)
                    if text is None:
                        # Try first string value
                        text = next(
                            (v for v in item.values() if isinstance(v, str)),
                            None
                        )
                    if text is None:
                        logger.warning(f"Could not extract text from item: {item}")
                        continue
                else:
                    text = str(item)
                texts.append(text)
                
            dataset = TextDataset(
                texts=texts,
                tokenizer=self.tokenizer,
                max_length=self.max_length,
                preprocessing_fn=self.preprocessing_fn
            )
            
        logger.info(f"Created {split} dataset with {len(dataset)} examples")
        return dataset
    
    def preview_samples(self, num_samples: int = 5) -> List[str]:
        """Preview sample knowledge patches"""
        samples = []
        for item in self.data[:num_samples]:
            if isinstance(item, dict):
                if "instruction" in item:
                    text = f"Instruction: {item['instruction']}"
                    if "input" in item:
                        text += f"\nInput: {item['input']}"
                    if "output" in item:
                        text += f"\nOutput: {item['output']}"
                else:
                    text = item.get("text", str(item))
            else:
                text = str(item)
            samples.append(text)
        return samples
    
    def save_processed(self, output_path: Union[str, Path]):
        """Save processed knowledge patches"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save as jsonl
        with open(output_path, "w", encoding="utf-8") as f:
            for item in self.data:
                f.write(json.dumps(item) + "\n")
                
        logger.info(f"Saved processed data to {output_path}")
