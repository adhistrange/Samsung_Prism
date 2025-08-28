"""
Data handling utilities for text datasets and preprocessing
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union, Any, Callable, Tuple
import json
from pathlib import Path
import logging

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

@dataclass
class DataCollator:
    """Collate text examples into batches
    
    Args:
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        padding: Padding strategy
    """
    
    tokenizer: PreTrainedTokenizer
    max_length: int = 512
    padding: bool = True
    
    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Extract input_ids and labels
        input_ids = [ex["input_ids"] for ex in examples]
        labels = [ex["labels"] if "labels" in ex else ex["input_ids"] for ex in examples]
        
        # Pad sequences
        if self.padding:
            input_ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(ids) for ids in input_ids],
                batch_first=True,
                padding_value=self.tokenizer.pad_token_id
            )
            labels = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(ids) for ids in labels],
                batch_first=True,
                padding_value=-100  # Ignore padding in loss
            )
        else:
            input_ids = torch.tensor(input_ids)
            labels = torch.tensor(labels)
        
        # Create attention mask
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

class TextDataset(Dataset):
    """Dataset for text data
    
    Args:
        texts: List of text examples or path to jsonl file
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        preprocessing_fn: Optional function to preprocess texts
    """
    
    def __init__(
        self,
        texts: Union[List[str], str, Path],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        preprocessing_fn: Optional[Callable[[str], str]] = None
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.preprocessing_fn = preprocessing_fn or (lambda x: x)
        
        # Load texts
        if isinstance(texts, (str, Path)):
            self.texts = self._load_jsonl(texts)
        else:
            self.texts = texts
            
        logger.info(f"Loaded dataset with {len(self.texts)} examples")
        
        # Tokenize texts
        self.encoded = self._encode_texts()
    
    def _load_jsonl(self, path: Union[str, Path]) -> List[str]:
        """Load texts from jsonl file"""
        path = Path(path)
        texts = []
        
        with open(path) as f:
            for line in f:
                item = json.loads(line.strip())
                if isinstance(item, dict):
                    # Extract text field from dict
                    if "text" in item:
                        texts.append(item["text"])
                    else:
                        # Try first value if no text field
                        texts.append(next(iter(item.values())))
                else:
                    texts.append(item)
                    
        return texts
    
    def _encode_texts(self) -> List[Dict[str, torch.Tensor]]:
        """Tokenize all texts"""
        encoded = []
        
        for text in self.texts:
            # Preprocess text
            text = self.preprocessing_fn(text)
            
            # Tokenize
            tokenized = self.tokenizer(
                text,
                max_length=self.max_length,
                truncation=True,
                padding=False,
                return_tensors=None
            )
            
            # Add to encoded list
            encoded.append({
                "input_ids": tokenized["input_ids"],
                "attention_mask": tokenized["attention_mask"]
            })
            
        return encoded
    
    def __len__(self) -> int:
        return len(self.encoded)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.encoded[idx]
    
    @property
    def vocab_size(self) -> int:
        """Get vocabulary size"""
        return self.tokenizer.vocab_size
    
    def save_to_disk(self, path: Union[str, Path]):
        """Save dataset to disk"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save texts
        texts_file = path / "texts.jsonl"
        with open(texts_file, 'w') as f:
            for text in self.texts:
                f.write(json.dumps({"text": text}) + "\n")
                
        logger.info(f"Saved dataset to {path}")
    
    @classmethod
    def load_from_disk(
        cls,
        path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        preprocessing_fn: Optional[Callable[[str], str]] = None
    ) -> "TextDataset":
        """Load dataset from disk"""
        path = Path(path)
        texts_file = path / "texts.jsonl"
        
        if not texts_file.exists():
            raise FileNotFoundError(f"Dataset not found at {texts_file}")
            
        return cls(
            texts=texts_file,
            tokenizer=tokenizer,
            max_length=max_length,
            preprocessing_fn=preprocessing_fn
        )
    
    def train_test_split(
        self,
        test_size: float = 0.1,
        seed: int = 42
    ) -> Tuple["TextDataset", "TextDataset"]:
        """Split dataset into train and test sets"""
        import numpy as np
        
        # Set random seed
        rng = np.random.RandomState(seed)
        
        # Get indices
        indices = np.arange(len(self))
        rng.shuffle(indices)
        
        split = int(len(self) * (1 - test_size))
        train_indices = indices[:split]
        test_indices = indices[split:]
        
        # Create new datasets
        train_texts = [self.texts[i] for i in train_indices]
        test_texts = [self.texts[i] for i in test_indices]
        
        train_dataset = TextDataset(
            texts=train_texts,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            preprocessing_fn=self.preprocessing_fn
        )
        
        test_dataset = TextDataset(
            texts=test_texts,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            preprocessing_fn=self.preprocessing_fn
        )
        
        return train_dataset, test_dataset
    
class InstructionDataset(TextDataset):
    """Dataset for instruction tuning
    
    Args:
        instructions: List of instruction dicts or path to jsonl file
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        preprocessing_fn: Optional function to preprocess texts
    """
    
    def __init__(
        self,
        instructions: Union[List[Dict[str, str]], str, Path],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        preprocessing_fn: Optional[Callable[[str], str]] = None
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.preprocessing_fn = preprocessing_fn or (lambda x: x)
        
        # Load instructions
        if isinstance(instructions, (str, Path)):
            self.instructions = self._load_jsonl(instructions)
        else:
            self.instructions = instructions
            
        logger.info(f"Loaded {len(self.instructions)} instructions")
        
        # Format instructions
        self.texts = self._format_instructions()
        
        # Tokenize
        self.encoded = self._encode_texts()
    
    def _format_instructions(self) -> List[str]:
        """Format instructions into prompt-completion pairs"""
        texts = []
        
        for item in self.instructions:
            if not isinstance(item, dict):
                raise ValueError("Instructions must be dicts with 'instruction' key")
                
            # Get components
            instruction = item.get("instruction", "")
            input_text = item.get("input", "")
            output = item.get("output", "")
            
            # Format prompt
            if input_text:
                prompt = f"Instruction: {instruction}\nInput: {input_text}\nOutput: "
            else:
                prompt = f"Instruction: {instruction}\nOutput: "
                
            # Add to texts
            texts.append(prompt + output)
            
        return texts
    
    def save_to_disk(self, path: Union[str, Path]):
        """Save dataset to disk"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save instructions
        instructions_file = path / "instructions.jsonl"
        with open(instructions_file, 'w') as f:
            for instruction in self.instructions:
                f.write(json.dumps(instruction) + "\n")
                
        logger.info(f"Saved instruction dataset to {path}")
    
    @classmethod
    def load_from_disk(
        cls,
        path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        preprocessing_fn: Optional[Callable[[str], str]] = None
    ) -> "InstructionDataset":
        """Load dataset from disk"""
        path = Path(path)
        instructions_file = path / "instructions.jsonl"
        
        if not instructions_file.exists():
            raise FileNotFoundError(f"Dataset not found at {instructions_file}")
            
        return cls(
            instructions=instructions_file,
            tokenizer=tokenizer,
            max_length=max_length,
            preprocessing_fn=preprocessing_fn
        )
