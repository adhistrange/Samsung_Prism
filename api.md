# PocketLoRA++ API Reference

## Core Modules

### pocketlora.engine

#### ModelLoader

**Class: `ModelLoader(model_name: str, device: str = "auto")`**

Handles model loading, quantization, and LoRA adapter integration.

```python
from pocketlora.engine.model_loader import ModelLoader

loader = ModelLoader("microsoft/DialoGPT-medium")
model, tokenizer = loader.load_quantized(bits=8)
```

Methods:
- `load_quantized(bits: int = 8, **kwargs) -> Tuple[PreTrainedModel, PreTrainedTokenizer]`
  - Load model with quantization
  - Parameters:
    - bits: Quantization bits (4, 8, or 16)
    - kwargs: Additional quantization parameters
  - Returns: Model and tokenizer tuple

- `load_with_adapter(adapter_path: str, **kwargs) -> Tuple[PeftModel, PreTrainedTokenizer]`
  - Load model with pre-trained LoRA adapter
  - Parameters:
    - adapter_path: Path to adapter directory
    - kwargs: Additional loading parameters
  - Returns: Model with adapter and tokenizer

- `apply_lora_config(config: LoraConfig) -> PeftModel`
  - Apply LoRA configuration to loaded model
  - Parameters:
    - config: LoRA configuration object
  - Returns: Model with LoRA layers

#### DynamicSwapper

**Class: `DynamicSwapper(model: nn.Module, swap_dir: str, max_memory_gb: float = 8.0)`**

Memory-mapped dynamic layer swapping for large models.

```python
from pocketlora.engine.swapper import DynamicSwapper

swapper = DynamicSwapper(model, "./swap_cache", max_memory_gb=16.0)
swapper.enable_swapping()
```

Methods:
- `enable_swapping(aggressive: bool = False) -> None`
  - Enable dynamic layer swapping
  - Parameters:
    - aggressive: Use aggressive swapping strategy

- `swap_layer_to_disk(layer_name: str) -> None`
  - Swap specific layer to disk
  - Parameters:
    - layer_name: Name of layer to swap

- `load_layer_from_disk(layer_name: str) -> nn.Module`
  - Load layer from disk to memory
  - Parameters:
    - layer_name: Name of layer to load
  - Returns: Loaded layer module

- `get_memory_stats() -> Dict[str, float]`
  - Get current memory usage statistics
  - Returns: Dictionary with memory statistics

#### Trainer

**Class: `Trainer(model: PeftModel, tokenizer: PreTrainedTokenizer, config: TrainingConfig)`**

Advanced training engine with gradient checkpointing and mixed precision.

```python
from pocketlora.engine.trainer import Trainer, TrainingConfig

config = TrainingConfig(
    learning_rate=2e-4,
    batch_size=4,
    gradient_accumulation_steps=4,
    max_steps=1000
)
trainer = Trainer(model, tokenizer, config)
```

Methods:
- `train(train_dataset: Dataset, eval_dataset: Dataset = None) -> TrainingResult`
  - Train the model
  - Parameters:
    - train_dataset: Training dataset
    - eval_dataset: Optional evaluation dataset
  - Returns: Training results and metrics

- `save_checkpoint(checkpoint_dir: str) -> None`
  - Save training checkpoint
  - Parameters:
    - checkpoint_dir: Directory to save checkpoint

- `load_checkpoint(checkpoint_dir: str) -> None`
  - Load training checkpoint
  - Parameters:
    - checkpoint_dir: Directory containing checkpoint

- `evaluate(eval_dataset: Dataset) -> Dict[str, float]`
  - Evaluate model on dataset
  - Parameters:
    - eval_dataset: Evaluation dataset
  - Returns: Evaluation metrics

#### Evaluator

**Class: `ModelEvaluator(model_path: str, metrics: List[str] = None)`**

Model evaluation with multiple metrics.

```python
from pocketlora.engine.evaluator import ModelEvaluator

evaluator = ModelEvaluator(
    "./adapters/my_bot",
    metrics=["perplexity", "bleu", "rouge"]
)
```

Methods:
- `evaluate(test_data: Dataset) -> Dict[str, Any]`
  - Evaluate model on test data
  - Parameters:
    - test_data: Test dataset
  - Returns: Dictionary of metric results

- `compute_perplexity(test_data: Dataset) -> float`
  - Compute model perplexity
  - Parameters:
    - test_data: Test dataset
  - Returns: Perplexity score

- `compute_bleu(predictions: List[str], references: List[str]) -> float`
  - Compute BLEU score
  - Parameters:
    - predictions: Model predictions
    - references: Reference texts
  - Returns: BLEU score

### pocketlora.data

#### KnowledgePatcher

**Class: `KnowledgePatcher(data_path: str, compression: str = "gzip")`**

Streaming loader for compressed knowledge patches.

```python
from pocketlora.data.patcher import KnowledgePatcher

patcher = KnowledgePatcher("data.jsonl.gz")
patches = patcher.load_patches(batch_size=1000)
```

Methods:
- `load_patches(batch_size: int = 1000) -> Iterator[List[Dict]]`
  - Load patches in batches
  - Parameters:
    - batch_size: Number of patches per batch
  - Returns: Iterator of patch batches

- `preprocess_patch(patch: Dict) -> Dict`
  - Preprocess individual patch
  - Parameters:
    - patch: Raw patch data
  - Returns: Preprocessed patch

- `validate_patch(patch: Dict) -> bool`
  - Validate patch format
  - Parameters:
    - patch: Patch to validate
  - Returns: True if valid, False otherwise

- `create_dataset(patches: List[Dict]) -> Dataset`
  - Create HuggingFace dataset from patches
  - Parameters:
    - patches: List of patches
  - Returns: HuggingFace Dataset object

#### DataPreprocessor

**Class: `DataPreprocessor(tokenizer: PreTrainedTokenizer, max_length: int = 512)`**

Text preprocessing and tokenization utilities.

```python
from pocketlora.data.preprocess import DataPreprocessor

preprocessor = DataPreprocessor(tokenizer, max_length=1024)
```

Methods:
- `tokenize_batch(texts: List[str]) -> BatchEncoding`
  - Tokenize batch of texts
  - Parameters:
    - texts: List of input texts
  - Returns: Tokenized batch

- `create_training_examples(input_text: str, target_text: str) -> Dict`
  - Create training example from input/target pair
  - Parameters:
    - input_text: Input text
    - target_text: Target text
  - Returns: Training example dictionary

- `apply_chat_template(messages: List[Dict]) -> str`
  - Apply chat template to conversation
  - Parameters:
    - messages: List of message dictionaries
  - Returns: Formatted conversation string

### pocketlora.persona

#### PersonaVault

**Class: `PersonaVault(vault_dir: str)`**

Management system for multiple persona adapters.

```python
from pocketlora.persona.vault import PersonaVault

vault = PersonaVault("./adapters")
personas = vault.list_personas()
```

Methods:
- `list_personas() -> List[str]`
  - List available personas
  - Returns: List of persona names

- `load_persona(persona_name: str) -> PeftModel`
  - Load specific persona adapter
  - Parameters:
    - persona_name: Name of persona to load
  - Returns: Model with persona adapter

- `save_persona(persona_name: str, model: PeftModel, metadata: Dict = None) -> None`
  - Save persona adapter
  - Parameters:
    - persona_name: Name for the persona
    - model: Model with adapter
    - metadata: Optional metadata dictionary

- `delete_persona(persona_name: str) -> None`
  - Delete persona adapter
  - Parameters:
    - persona_name: Name of persona to delete

- `get_persona_info(persona_name: str) -> Dict`
  - Get persona metadata
  - Parameters:
    - persona_name: Name of persona
  - Returns: Persona metadata dictionary

#### PersonaMerger

**Class: `PersonaMerger(base_model: PreTrainedModel)`**

Merge multiple LoRA adapters into combined personas.

```python
from pocketlora.persona.merge import PersonaMerger

merger = PersonaMerger(base_model)
merged = merger.merge_adapters(["casual", "technical"], [0.6, 0.4])
```

Methods:
- `merge_adapters(adapter_paths: List[str], weights: List[float], strategy: str = "weighted_average") -> PeftModel`
  - Merge multiple adapters
  - Parameters:
    - adapter_paths: List of adapter paths
    - weights: Merge weights for each adapter
    - strategy: Merging strategy
  - Returns: Model with merged adapter

- `merge_svd(adapters: List[PeftModel], rank: int = 16) -> PeftModel`
  - Merge adapters using SVD decomposition
  - Parameters:
    - adapters: List of adapter models
    - rank: Target rank for merged adapter
  - Returns: Model with SVD-merged adapter

- `compute_adapter_similarity(adapter1: PeftModel, adapter2: PeftModel) -> float`
  - Compute similarity between adapters
  - Parameters:
    - adapter1: First adapter
    - adapter2: Second adapter
  - Returns: Similarity score (0-1)

#### PersonaApplier

**Class: `PersonaApplier(model: PeftModel, tokenizer: PreTrainedTokenizer)`**

Runtime persona application and text generation.

```python
from pocketlora.persona.apply import PersonaApplier

applier = PersonaApplier(model, tokenizer)
response = applier.generate("Hello!", persona="casual")
```

Methods:
- `generate(input_text: str, persona: str = None, **kwargs) -> str`
  - Generate text with specific persona
  - Parameters:
    - input_text: Input text prompt
    - persona: Persona to use (optional)
    - kwargs: Generation parameters
  - Returns: Generated text

- `switch_persona(persona_name: str) -> None`
  - Switch to different persona
  - Parameters:
    - persona_name: Name of persona to switch to

- `batch_generate(inputs: List[str], persona: str = None, **kwargs) -> List[str]`
  - Generate batch of responses
  - Parameters:
    - inputs: List of input texts
    - persona: Persona to use
    - kwargs: Generation parameters
  - Returns: List of generated texts

## Configuration Classes

### TrainingConfig

**Class: `TrainingConfig`**

Configuration for training parameters.

```python
from pocketlora.config import TrainingConfig

config = TrainingConfig(
    learning_rate=2e-4,
    batch_size=4,
    gradient_accumulation_steps=4,
    max_steps=1000,
    warmup_steps=100,
    weight_decay=0.01,
    save_steps=250,
    eval_steps=250,
    logging_steps=50
)
```

Attributes:
- `learning_rate: float = 2e-4` - Learning rate
- `batch_size: int = 4` - Training batch size
- `gradient_accumulation_steps: int = 4` - Gradient accumulation steps
- `max_steps: int = 1000` - Maximum training steps
- `warmup_steps: int = 100` - Warmup steps
- `weight_decay: float = 0.01` - Weight decay
- `save_steps: int = 250` - Steps between checkpoints
- `eval_steps: int = 250` - Steps between evaluations
- `logging_steps: int = 50` - Steps between log outputs

### LoRAConfig

**Class: `LoRAConfig`**

Configuration for LoRA adapter parameters.

```python
from pocketlora.config import LoRAConfig

lora_config = LoRAConfig(
    r=16,
    alpha=32,
    dropout=0.1,
    target_modules=["q_proj", "v_proj", "o_proj"]
)
```

Attributes:
- `r: int = 16` - LoRA rank
- `alpha: int = 32` - LoRA alpha parameter
- `dropout: float = 0.1` - LoRA dropout
- `target_modules: List[str]` - Target modules for LoRA
- `bias: str = "none"` - Bias handling ("none", "all", "lora_only")
- `task_type: str = "CAUSAL_LM"` - Task type

## Utility Functions

### pocketlora.utils

```python
from pocketlora.utils import (
    get_model_memory_usage,
    find_optimal_batch_size,
    calculate_lora_parameters,
    estimate_training_time
)

# Get model memory usage
memory_gb = get_model_memory_usage(model)

# Find optimal batch size
batch_size = find_optimal_batch_size(model, tokenizer, max_memory_gb=16)

# Calculate LoRA parameter count
lora_params = calculate_lora_parameters(model, r=16)

# Estimate training time
time_estimate = estimate_training_time(
    dataset_size=10000,
    batch_size=4,
    gradient_accumulation_steps=4,
    model_size="1.3B"
)
```

## Error Handling

### Common Exceptions

```python
from pocketlora.exceptions import (
    PocketLoRAError,
    ModelLoadingError,
    AdapterError,
    TrainingError,
    PersonaError
)

try:
    model = loader.load_quantized(bits=4)
except ModelLoadingError as e:
    print(f"Failed to load model: {e}")

try:
    vault.load_persona("nonexistent")
except PersonaError as e:
    print(f"Persona error: {e}")
```

## CLI Reference

### Training Command

```bash
python -m pocketlora.cli.train [OPTIONS]

Options:
  --model TEXT              Model name or path [required]
  --data TEXT              Training data path [required]
  --output TEXT            Output adapter directory [required]
  --persona TEXT           Persona name [default: default]
  --config TEXT            Configuration file path
  --learning_rate FLOAT    Learning rate [default: 2e-4]
  --batch_size INTEGER     Batch size [default: 4]
  --max_steps INTEGER      Maximum training steps [default: 1000]
  --lora_r INTEGER         LoRA rank [default: 16]
  --lora_alpha INTEGER     LoRA alpha [default: 32]
  --quantization TEXT      Quantization (4bit, 8bit, none) [default: 8bit]
  --flash_attention        Enable FlashAttention
  --gradient_checkpointing Enable gradient checkpointing
  --mixed_precision        Enable mixed precision training
  --enable_swapping       Enable dynamic layer swapping
  --swap_dir TEXT         Swap directory [default: ./swap_cache]
  --wandb_project TEXT    Weights & Biases project name
  --resume_from TEXT      Resume from checkpoint
  --help                  Show this message and exit
```

### Merge Command

```bash
python -m pocketlora.cli.merge [OPTIONS]

Options:
  --adapters TEXT...      List of adapter paths [required]
  --output TEXT          Output merged adapter path [required]
  --weights FLOAT...     Merge weights for each adapter
  --strategy TEXT        Merge strategy [default: weighted_average]
  --name TEXT           Name for merged adapter
  --description TEXT    Description for merged adapter
  --help                Show this message and exit
```

### Persona Command

```bash
python -m pocketlora.cli.persona [OPTIONS]

Options:
  --model TEXT              Base model name or path [required]
  --persona_vault TEXT      Persona vault directory [required]
  --interactive            Launch interactive mode
  --persona TEXT           Default persona to load
  --temperature FLOAT      Generation temperature [default: 0.7]
  --max_length INTEGER     Maximum generation length [default: 512]
  --help                   Show this message and exit
```

## Examples

### Basic Training

```python
from pocketlora import PocketLoRA

# Initialize PocketLoRA
pocket = PocketLoRA("microsoft/DialoGPT-medium")

# Load and train
pocket.load_data("training_data.jsonl.gz")
pocket.train(
    output_dir="./my_adapter",
    learning_rate=2e-4,
    max_steps=1000
)

# Generate with trained adapter
response = pocket.generate("Hello, how are you?")
print(response)
```

### Multi-Persona Workflow

```python
from pocketlora.persona import PersonaManager

# Setup persona manager
manager = PersonaManager("./persona_vault")

# Train multiple personas
manager.train_persona(
    "casual",
    data="casual_data.jsonl.gz",
    model="microsoft/DialoGPT-medium"
)
manager.train_persona(
    "technical", 
    data="technical_data.jsonl.gz",
    model="microsoft/DialoGPT-medium"
)

# Create merged persona
manager.merge_personas(
    ["casual", "technical"],
    weights=[0.7, 0.3],
    name="balanced"
)

# Use personas
casual_response = manager.generate("Hi there!", persona="casual")
technical_response = manager.generate("Explain AI", persona="technical") 
balanced_response = manager.generate("Hello", persona="balanced")
```

### Advanced Configuration

```python
from pocketlora import PocketLoRA, TrainingConfig, LoRAConfig

# Custom configurations
training_config = TrainingConfig(
    learning_rate=1e-4,
    batch_size=2,
    gradient_accumulation_steps=8,
    max_steps=2000,
    warmup_ratio=0.1,
    weight_decay=0.01,
    gradient_checkpointing=True,
    mixed_precision=True
)

lora_config = LoRAConfig(
    r=32,
    alpha=64,
    dropout=0.1,
    target_modules=["q_proj", "v_proj", "o_proj", "gate_proj"]
)

# Initialize with configs
pocket = PocketLoRA(
    model_name="facebook/opt-1.3b",
    training_config=training_config,
    lora_config=lora_config,
    quantization="4bit",
    enable_swapping=True
)

# Train with advanced features
pocket.train(
    data_path="large_dataset.jsonl.gz",
    output_dir="./advanced_adapter",
    eval_data="eval_data.jsonl.gz",
    wandb_project="my_project"
)
```
