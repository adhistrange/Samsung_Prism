# PocketLoRA++ Usage Guide

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA 11.7+ (for GPU acceleration)
- 16GB+ RAM (32GB+ recommended for large models)
- 50GB+ free disk space

### Install from Source
```bash
git clone https://github.com/your-org/pocketlora-plus.git
cd pocketlora-plus
pip install -e .
```

### Install from PyPI
```bash
pip install pocketlora-plus
```

## Quick Start Tutorial

### 1. Prepare Your Data
Create knowledge patches in JSONL format:
```bash
# examples/my_data.jsonl
{"input": "What is machine learning?", "target": "Machine learning is a subset of AI..."}
{"input": "Explain neural networks", "target": "Neural networks are computing systems..."}
```

Compress for efficiency:
```bash
gzip examples/my_data.jsonl
```

### 2. Fine-tune a Model
```bash
python -m pocketlora.cli.train \
    --model microsoft/DialoGPT-medium \
    --data examples/my_data.jsonl.gz \
    --output ./adapters/my_bot \
    --persona casual \
    --max_steps 1000 \
    --learning_rate 2e-4 \
    --batch_size 4 \
    --gradient_accumulation_steps 4
```

### 3. Test Your Adapter
```python
from pocketlora.engine.model_loader import ModelLoader
from pocketlora.persona.apply import PersonaApplier

# Load model with adapter
loader = ModelLoader("microsoft/DialoGPT-medium")
model, tokenizer = loader.load_with_adapter("./adapters/my_bot")

# Apply persona
applier = PersonaApplier(model, tokenizer)
response = applier.generate("Hello, how are you?", persona="casual")
print(response)  # "Hey there! I'm doing great, thanks for asking!"
```

## Advanced Usage

### Custom Training Configuration
Create a training config file:
```yaml
# config/my_training.yaml
model:
  name: "facebook/opt-1.3b"
  quantization: "8bit"
  flash_attention: true

training:
  learning_rate: 1e-4
  batch_size: 2
  gradient_accumulation_steps: 8
  max_steps: 2000
  warmup_steps: 100
  weight_decay: 0.01
  
lora:
  r: 16
  alpha: 32
  dropout: 0.1
  target_modules: ["q_proj", "v_proj", "o_proj"]

swapping:
  enabled: true
  swap_dir: "./swap_cache"
  cache_size: "4GB"
  prefetch_layers: 3
```

Run with custom config:
```bash
python -m pocketlora.cli.train --config config/my_training.yaml
```

### Multi-Persona Training
Train different personas simultaneously:
```bash
# Train casual persona
python -m pocketlora.cli.train \
    --model facebook/opt-1.3b \
    --data casual_conversations.jsonl.gz \
    --output ./adapters/casual \
    --persona casual

# Train technical persona
python -m pocketlora.cli.train \
    --model facebook/opt-1.3b \
    --data technical_docs.jsonl.gz \
    --output ./adapters/technical \
    --persona technical

# Merge personas
python -m pocketlora.cli.merge \
    --adapters ./adapters/casual ./adapters/technical \
    --output ./adapters/balanced \
    --weights 0.6 0.4 \
    --merge_strategy "weighted_average"
```

### Interactive Persona Swapping
```bash
python -m pocketlora.cli.persona \
    --model facebook/opt-1.3b \
    --persona_vault ./adapters/ \
    --interactive
```

This launches an interactive session:
```
🤖 PocketLoRA++ Interactive Mode

Available personas: casual, technical, balanced
Current persona: casual

> How do neural networks work?
[casual] Neural networks are like artificial brains that learn patterns...

> /switch technical
Switched to persona: technical

> How do neural networks work?
[technical] Neural networks are computational graphs consisting of interconnected nodes...

> /help
Commands:
  /switch <persona>  - Switch to different persona
  /list             - List available personas
  /merge <p1> <p2>  - Create merged persona
  /exit             - Exit interactive mode
```

### Batch Processing
Process multiple datasets in parallel:
```python
from pocketlora.engine.trainer import BatchTrainer
from pocketlora.data.patcher import KnowledgePatcher

# Setup batch trainer
trainer = BatchTrainer(
    model_name="microsoft/DialoGPT-medium",
    output_dir="./batch_adapters"
)

# Define training jobs
jobs = [
    {
        "name": "customer_service",
        "data": "customer_service.jsonl.gz",
        "persona": "helpful",
        "config": "config/customer_service.yaml"
    },
    {
        "name": "technical_support", 
        "data": "technical_support.jsonl.gz",
        "persona": "technical",
        "config": "config/technical.yaml"
    }
]

# Run batch training
results = trainer.train_batch(jobs, parallel=True, max_workers=2)

for result in results:
    print(f"Job {result['name']}: {result['status']}")
    print(f"Final loss: {result['final_loss']:.4f}")
    print(f"Training time: {result['duration']:.1f}s")
```

### Evaluation and Monitoring
```python
from pocketlora.engine.evaluator import ModelEvaluator
from pocketlora.data.patcher import KnowledgePatcher

# Load test data
patcher = KnowledgePatcher("test_data.jsonl.gz")
test_data = patcher.load_patches()

# Evaluate model
evaluator = ModelEvaluator(
    model_path="./adapters/my_bot",
    metrics=["perplexity", "bleu", "rouge", "bertscore"]
)

results = evaluator.evaluate(test_data)
print(f"Perplexity: {results['perplexity']:.2f}")
print(f"BLEU Score: {results['bleu']:.3f}")
print(f"ROUGE-L: {results['rouge']['rouge-l']:.3f}")
```

### Memory Optimization Tips

Use Gradient Checkpointing:
```python
trainer = Trainer(
    gradient_checkpointing=True,
    gradient_checkpointing_ratio=0.5
)
```

Enable Layer Swapping:
```python
from pocketlora.engine.swapper import DynamicSwapper

swapper = DynamicSwapper(
    model=model,
    swap_dir="./swap_cache",
    max_memory_gb=8,
    aggressive_swapping=True
)
```

Optimize Batch Size:
```python
# Auto-find optimal batch size
from pocketlora.engine.utils import find_optimal_batch_size

optimal_batch_size = find_optimal_batch_size(
    model=model,
    tokenizer=tokenizer,
    sample_data=sample_batch,
    max_memory_gb=16
)
```

## Troubleshooting

### Common Issues

Out of Memory Errors:
```bash
# Reduce batch size and enable swapping
python -m pocketlora.cli.train \
    --batch_size 1 \
    --gradient_accumulation_steps 16 \
    --enable_swapping \
    --swap_aggressive
```

Slow Training:
```bash
# Enable optimizations
python -m pocketlora.cli.train \
    --flash_attention \
    --mixed_precision \
    --compile_model \
    --dataloader_num_workers 4
```

Quality Issues:
```bash
# Increase LoRA rank and adjust learning rate
python -m pocketlora.cli.train \
    --lora_r 32 \
    --lora_alpha 64 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.1
```

### Performance Monitoring
```python
from pocketlora.engine.utils import TrainingMonitor

monitor = TrainingMonitor(
    log_interval=100,
    memory_monitoring=True,
    wandb_logging=True
)

# Monitor training
with monitor:
    trainer.train()

# View results
monitor.plot_metrics()
monitor.save_report("training_report.html")
```

## Best Practices

1. Data Quality: Clean and validate your training data
2. Incremental Training: Start with small datasets, gradually increase
3. Regular Checkpoints: Save adapters frequently during training
4. Version Control: Keep track of adapter versions and configurations
5. Testing: Always evaluate on held-out test sets
6. Documentation: Document your personas and use cases

## Integration Examples

### Hugging Face Integration
```python
from transformers import pipeline
from pocketlora.persona.apply import PersonaApplier

# Create pipeline with persona
applier = PersonaApplier.from_pretrained("./adapters/my_bot")
generator = pipeline(
    "text-generation",
    model=applier.model,
    tokenizer=applier.tokenizer
)

# Generate with persona
result = generator(
    "Hello, how can I help you?",
    max_length=100,
    persona="helpful"
)
```

### API Server Integration
```python
from fastapi import FastAPI
from pocketlora.persona.vault import PersonaVault

app = FastAPI()
vault = PersonaVault("./adapters")

@app.post("/generate")
async def generate(text: str, persona: str = "default"):
    model = vault.load_persona(persona)
    response = model.generate(text)
    return {"response": response, "persona": persona}
```
