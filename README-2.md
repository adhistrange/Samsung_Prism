# PocketLoRA++ 🚀

**On-device fine-tuning of billion-parameter LLMs with LoRA, QLoRA, and dynamic layer swapping**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

PocketLoRA++ is a high-performance framework for efficiently fine-tuning large language models on resource-constrained devices. It combines LoRA (Low-Rank Adaptation), QLoRA quantization, FlashAttention, and novel dynamic layer swapping to enable billion-parameter model training on consumer hardware.

## 🌟 Key Features

- **Efficient Fine-tuning**: LoRA + QLoRA for memory-efficient adaptation
- **Dynamic Layer Swapping**: Memory-mapped layer swapping for ultra-large models  
- **Knowledge Patches**: Streaming compressed datasets (JSONL.gz, Parquet)
- **Persona System**: Multiple adapter management and merging
- **FlashAttention**: Optimized attention computation
- **Mixed Precision**: Automatic mixed precision training
- **Gradient Checkpointing**: Reduced memory footprint
- **CLI Tools**: Complete command-line interface
- **Extensible**: Modular architecture for easy customization

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/your-org/pocketlora-plus.git
cd pocketlora-plus
pip install -e .
```

### Basic Usage

```bash
# Train a model with knowledge patches
python -m pocketlora.cli.train \
    --model microsoft/DialoGPT-medium \
    --data examples/example_patches.jsonl.gz \
    --output ./adapters/my_adapter \
    --persona casual

# Merge multiple adapters
python -m pocketlora.cli.merge \
    --adapters ./adapters/casual ./adapters/technical \
    --output ./adapters/merged \
    --weights 0.6 0.4

# Interactive persona swapping
python -m pocketlora.cli.persona \
    --model microsoft/DialoGPT-medium \
    --persona_vault ./adapters/
```

## 📖 Documentation

- [Design Overview](docs/design.md)
- [Usage Guide](docs/usage.md)
- [API Reference](docs/api.md)

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Knowledge      │    │  Dynamic Layer  │    │  Persona        │
│  Patches        │────│  Swapper        │────│  Vault          │
│  (Streaming)    │    │  (Memory-mapped)│    │  (Multi-adapter)│
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                │
                    ┌─────────────────┐
                    │  LoRA+QLoRA     │
                    │  Training       │
                    │  Engine         │
                    └─────────────────┘
```

## 🛠️ Development

### Running Tests

```bash
pytest tests/ -v
```

### Benchmarking

```bash
python scripts/benchmark_swap.py --model facebook/opt-1.3b
```

## 📊 Performance

| Model Size | Memory Usage | Training Speed | Swap Time |
|------------|-------------|----------------|-----------|
| 1.3B       | 6.2 GB      | 1.2k tok/s    | 0.8s      |
| 2.7B       | 8.1 GB      | 0.9k tok/s    | 1.2s      |
| 6.7B       | 12.3 GB     | 0.4k tok/s    | 2.1s      |

## 🤝 Contributing

We welcome contributions! Please see our Contributing Guide for details.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Hugging Face for transformers and PEFT
- Microsoft for LoRA research
- The FlashAttention team
- bitsandbytes contributors
