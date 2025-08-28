#!/usr/bin/env python3
"""
PocketLoRA++ Training CLI
Command-line interface for fine-tuning models with LoRA adapters
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Optional, Dict, Any
import yaml
import torch
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.logging import RichHandler
from rich.table import Table

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pocketlora.engine.model_loader import ModelLoader
from pocketlora.engine.trainer import Trainer, TrainingConfig
from pocketlora.data.patcher import KnowledgePatcher
from pocketlora.config import LoRAConfig, SwappingConfig
from pocketlora.utils import estimate_memory_usage, setup_logging

# Setup rich console and logging
console = Console()
logger = logging.getLogger(__name__)

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="PocketLoRA++ Training CLI - Fine-tune LLMs with LoRA adapters",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic training
  python -m pocketlora.cli.train \\
    --model microsoft/DialoGPT-medium \\
    --data examples/training_data.jsonl.gz \\
    --output ./adapters/my_bot

  # Advanced training with custom config
  python -m pocketlora.cli.train \\
    --config config/training.yaml \\
    --wandb_project my_project \\
    --enable_swapping

  # Resume from checkpoint
  python -m pocketlora.cli.train \\
    --resume_from ./checkpoints/checkpoint-500 \\
    --data additional_data.jsonl.gz
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--model", 
        type=str, 
        required=True,
        help="Model name or path (e.g., microsoft/DialoGPT-medium)"
    )
    parser.add_argument(
        "--data", 
        type=str, 
        required=True,
        help="Training data path (JSONL or JSONL.gz format)"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        required=True,
        help="Output directory for trained adapter"
    )
    
    # Optional arguments
    parser.add_argument(
        "--config", 
        type=str,
        help="Configuration file path (YAML format)"
    )
    parser.add_argument(
        "--persona", 
        type=str, 
        default="default",
        help="Persona name for the adapter (default: default)"
    )
    parser.add_argument(
        "--eval_data", 
        type=str,
        help="Evaluation data path (optional)"
    )
    
    # Training parameters
    parser.add_argument(
        "--learning_rate", 
        type=float, 
        default=2e-4,
        help="Learning rate (default: 2e-4)"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=4,
        help="Training batch size (default: 4)"
    )
    parser.add_argument(
        "--gradient_accumulation_steps", 
        type=int, 
        default=4,
        help="Gradient accumulation steps (default: 4)"
    )
    parser.add_argument(
        "--max_steps", 
        type=int, 
        default=1000,
        help="Maximum training steps (default: 1000)"
    )
    parser.add_argument(
        "--warmup_steps", 
        type=int, 
        default=100,
        help="Warmup steps (default: 100)"
    )
    parser.add_argument(
        "--save_steps", 
        type=int, 
        default=250,
        help="Steps between checkpoints (default: 250)"
    )
    parser.add_argument(
        "--eval_steps", 
        type=int, 
        default=250,
        help="Steps between evaluations (default: 250)"
    )
    parser.add_argument(
        "--logging_steps", 
        type=int, 
        default=50,
        help="Steps between log outputs (default: 50)"
    )
    
    # LoRA parameters
    parser.add_argument(
        "--lora_r", 
        type=int, 
        default=16,
        help="LoRA rank (default: 16)"
    )
    parser.add_argument(
        "--lora_alpha", 
        type=int, 
        default=32,
        help="LoRA alpha parameter (default: 32)"
    )
    parser.add_argument(
        "--lora_dropout", 
        type=float, 
        default=0.1,
        help="LoRA dropout (default: 0.1)"
    )
    parser.add_argument(
        "--target_modules", 
        type=str, 
        nargs="+",
        default=["q_proj", "v_proj"],
        help="Target modules for LoRA (default: q_proj v_proj)"
    )
    
    # Model configuration
    parser.add_argument(
        "--quantization", 
        type=str, 
        choices=["none", "4bit", "8bit"],
        default="8bit",
        help="Quantization mode (default: 8bit)"
    )
    parser.add_argument(
        "--max_sequence_length", 
        type=int, 
        default=512,
        help="Maximum sequence length (default: 512)"
    )
    parser.add_argument(
        "--device", 
        type=str, 
        default="auto",
        help="Device to use (auto, cuda, cpu) (default: auto)"
    )
    
    # Optimization flags
    parser.add_argument(
        "--flash_attention", 
        action="store_true",
        help="Enable FlashAttention (requires flash-attn package)"
    )
    parser.add_argument(
        "--gradient_checkpointing", 
        action="store_true",
        help="Enable gradient checkpointing to save memory"
    )
    parser.add_argument(
        "--mixed_precision", 
        action="store_true",
        help="Enable mixed precision training"
    )
    parser.add_argument(
        "--compile_model", 
        action="store_true",
        help="Compile model with torch.compile (PyTorch 2.0+)"
    )
    
    # Memory management
    parser.add_argument(
        "--enable_swapping", 
        action="store_true",
        help="Enable dynamic layer swapping"
    )
    parser.add_argument(
        "--swap_dir", 
        type=str, 
        default="./swap_cache",
        help="Directory for layer swapping (default: ./swap_cache)"
    )
    parser.add_argument(
        "--swap_aggressive", 
        action="store_true",
        help="Use aggressive swapping strategy"
    )
    parser.add_argument(
        "--max_memory_gb", 
        type=float, 
        default=8.0,
        help="Maximum memory usage in GB (default: 8.0)"
    )
    
    # Logging and monitoring
    parser.add_argument(
        "--wandb_project", 
        type=str,
        help="Weights & Biases project name"
    )
    parser.add_argument(
        "--wandb_run_name", 
        type=str,
        help="Weights & Biases run name"
    )
    parser.add_argument(
        "--log_level", 
        type=str, 
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)"
    )
    
    # Resume training
    parser.add_argument(
        "--resume_from", 
        type=str,
        help="Resume training from checkpoint directory"
    )
    
    # Data processing
    parser.add_argument(
        "--dataloader_num_workers", 
        type=int, 
        default=4,
        help="Number of dataloader workers (default: 4)"
    )
    parser.add_argument(
        "--preprocessing_num_workers", 
        type=int, 
        default=4,
        help="Number of preprocessing workers (default: 4)"
    )
    parser.add_argument(
        "--shuffle_data", 
        action="store_true", 
        default=True,
        help="Shuffle training data (default: True)"
    )
    
    # Validation
    parser.add_argument(
        "--dry_run", 
        action="store_true",
        help="Perform dry run without actual training"
    )
    parser.add_argument(
        "--validate_config", 
        action="store_true",
        help="Validate configuration and exit"
    )

    return parser.parse_args()

def load_config_file(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded configuration from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Failed to load config file {config_path}: {e}")
        sys.exit(1)

def merge_configs(args: argparse.Namespace, config_file: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge command line arguments with config file"""
    # Start with config file if provided
    config = config_file or {}
    
    # Override with command line arguments
    cli_config = {
        "model": {
            "name": args.model,
            "quantization": args.quantization,
            "max_sequence_length": args.max_sequence_length,
            "device": args.device,
        },
        "training": {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_steps": args.max_steps,
            "warmup_steps": args.warmup_steps,
            "save_steps": args.save_steps,
            "eval_steps": args.eval_steps,
            "logging_steps": args.logging_steps,
            "gradient_checkpointing": args.gradient_checkpointing,
            "mixed_precision": args.mixed_precision,
            "compile_model": args.compile_model,
        },
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": args.target_modules,
        },
        "data": {
            "train_path": args.data,
            "eval_path": args.eval_data,
            "dataloader_num_workers": args.dataloader_num_workers,
            "preprocessing_num_workers": args.preprocessing_num_workers,
            "shuffle_data": args.shuffle_data,
        },
        "optimization": {
            "flash_attention": args.flash_attention,
        },
        "swapping": {
            "enabled": args.enable_swapping,
            "swap_dir": args.swap_dir,
            "aggressive": args.swap_aggressive,
            "max_memory_gb": args.max_memory_gb,
        },
        "output": {
            "output_dir": args.output,
            "persona": args.persona,
            "resume_from": args.resume_from,
        },
        "logging": {
            "level": args.log_level,
            "wandb_project": args.wandb_project,
            "wandb_run_name": args.wandb_run_name,
        }
    }
    
    # Deep merge configurations
    def deep_merge(base_dict: Dict, override_dict: Dict) -> Dict:
        result = base_dict.copy()
        for key, value in override_dict.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = deep_merge(result[key], value)
            else:
                result[key] = value
        return result
    
    return deep_merge(config, cli_config)

def validate_configuration(config: Dict[str, Any]) -> bool:
    """Validate training configuration"""
    errors = []
    
    # Check required paths
    if not os.path.exists(config["data"]["train_path"]):
        errors.append(f"Training data not found: {config['data']['train_path']}")
    
    if config["data"]["eval_path"] and not os.path.exists(config["data"]["eval_path"]):
        errors.append(f"Evaluation data not found: {config['data']['eval_path']}")
    
    # Check model parameters
    if config["lora"]["r"] <= 0:
        errors.append("LoRA rank must be positive")
    
    if config["lora"]["alpha"] <= 0:
        errors.append("LoRA alpha must be positive")
    
    if config["training"]["learning_rate"] <= 0:
        errors.append("Learning rate must be positive")
    
    if config["training"]["batch_size"] <= 0:
        errors.append("Batch size must be positive")
    
    # Check memory constraints
    if config["swapping"]["max_memory_gb"] <= 0:
        errors.append("Max memory must be positive")
    
    # Check device availability
    if config["model"]["device"] == "cuda" and not torch.cuda.is_available():
        errors.append("CUDA device requested but not available")
    
    if errors:
        console.print("\n[red]Configuration Validation Errors:[/red]")
        for error in errors:
            console.print(f"  • {error}")
        return False
    
    console.print("[green]✓ Configuration validation passed[/green]")
    return True

def print_training_summary(config: Dict[str, Any]):
    """Print training configuration summary"""
    table = Table(title="Training Configuration Summary", show_header=True, header_style="bold magenta")
    table.add_column("Parameter", style="cyan", no_wrap=True)
    table.add_column("Value", style="green")
    
    # Model configuration
    table.add_row("Model", config["model"]["name"])
    table.add_row("Quantization", config["model"]["quantization"])
    table.add_row("Max Sequence Length", str(config["model"]["max_sequence_length"]))
    table.add_row("Device", config["model"]["device"])
    
    # Training parameters
    table.add_row("", "")  # Separator
    table.add_row("Learning Rate", f"{config['training']['learning_rate']:.2e}")
    table.add_row("Batch Size", str(config["training"]["batch_size"]))
    table.add_row("Gradient Accumulation", str(config["training"]["gradient_accumulation_steps"]))
    table.add_row("Max Steps", str(config["training"]["max_steps"]))
    table.add_row("Warmup Steps", str(config["training"]["warmup_steps"]))
    
    # LoRA configuration
    table.add_row("", "")  # Separator
    table.add_row("LoRA Rank", str(config["lora"]["r"]))
    table.add_row("LoRA Alpha", str(config["lora"]["alpha"]))
    table.add_row("LoRA Dropout", str(config["lora"]["dropout"]))
    table.add_row("Target Modules", ", ".join(config["lora"]["target_modules"]))
    
    # Optimization features
    table.add_row("", "")  # Separator
    table.add_row("Flash Attention", "✓" if config["optimization"]["flash_attention"] else "✗")
    table.add_row("Gradient Checkpointing", "✓" if config["training"]["gradient_checkpointing"] else "✗")
    table.add_row("Mixed Precision", "✓" if config["training"]["mixed_precision"] else "✗")
    table.add_row("Layer Swapping", "✓" if config["swapping"]["enabled"] else "✗")
    
    console.print(table)

def setup_training_environment(config: Dict[str, Any]):
    """Setup training environment and directories"""
    # Create output directory
    output_dir = Path(config["output"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create swap directory if swapping enabled
    if config["swapping"]["enabled"]:
        swap_dir = Path(config["swapping"]["swap_dir"])
        swap_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    setup_logging(
        level=config["logging"]["level"],
        log_file=output_dir / "training.log"
    )
    
    # Save configuration
    config_save_path = output_dir / "training_config.yaml"
    with open(config_save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
    
    logger.info(f"Training environment setup complete")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Configuration saved to: {config_save_path}")

def estimate_training_resources(config: Dict[str, Any]) -> Dict[str, Any]:
    """Estimate training resource requirements"""
    model_name = config["model"]["name"]
    batch_size = config["training"]["batch_size"]
    max_length = config["model"]["max_sequence_length"]
    quantization = config["model"]["quantization"]
    
    # Estimate memory usage
    memory_estimate = estimate_memory_usage(
        model_name=model_name,
        batch_size=batch_size,
        sequence_length=max_length,
        quantization=quantization,
        gradient_checkpointing=config["training"]["gradient_checkpointing"]
    )
    
    # Estimate training time
    max_steps = config["training"]["max_steps"]
    gradient_accumulation = config["training"]["gradient_accumulation_steps"]
    
    # Rough estimates based on model size and hardware
    if "1.3b" in model_name.lower():
        steps_per_second = 2.0 if torch.cuda.is_available() else 0.5
    elif "2.7b" in model_name.lower():
        steps_per_second = 1.2 if torch.cuda.is_available() else 0.3
    elif "6.7b" in model_name.lower():
        steps_per_second = 0.6 if torch.cuda.is_available() else 0.1
    else:
        steps_per_second = 1.0 if torch.cuda.is_available() else 0.3
    
    estimated_time_seconds = max_steps / steps_per_second
    estimated_time_hours = estimated_time_seconds / 3600
    
    return {
        "memory_gb": memory_estimate,
        "estimated_time_hours": estimated_time_hours,
        "steps_per_second": steps_per_second,
    }

def main():
    """Main training function"""
    # Parse arguments
    args = parse_arguments()
    
    # Load config file if provided
    config_file = None
    if args.config:
        config_file = load_config_file(args.config)
    
    # Merge configurations
    config = merge_configs(args, config_file)
    
    # Validate configuration
    if args.validate_config:
        validate_configuration(config)
        sys.exit(0)
    
    if not validate_configuration(config):
        sys.exit(1)
    
    # Setup training environment
    setup_training_environment(config)
    
    # Print training summary
    console.print("\n🚀 [bold blue]PocketLoRA++ Training Starting[/bold blue]\n")
    print_training_summary(config)
    
    # Estimate resources
    resource_estimates = estimate_training_resources(config)
    console.print(f"\n📊 [yellow]Resource Estimates:[/yellow]")
    console.print(f"  • Memory Usage: ~{resource_estimates['memory_gb']:.1f} GB")
    console.print(f"  • Estimated Time: ~{resource_estimates['estimated_time_hours']:.1f} hours")
    console.print(f"  • Training Speed: ~{resource_estimates['steps_per_second']:.1f} steps/sec")
    
    # Check if dry run
    if args.dry_run:
        console.print("\n[yellow]Dry run completed successfully![/yellow]")
        sys.exit(0)
    
    try:
        # Initialize model loader
        console.print("\n📦 Loading model...")
        model_loader = ModelLoader(
            model_name=config["model"]["name"],
            device=config["model"]["device"]
        )
        
        # Load model with quantization
        if config["model"]["quantization"] == "none":
            model, tokenizer = model_loader.load_model()
        else:
            bits = 8 if config["model"]["quantization"] == "8bit" else 4
            model, tokenizer = model_loader.load_quantized(bits=bits)
        
        console.print("[green]✓ Model loaded successfully[/green]")
        
        # Configure LoRA
        lora_config = LoRAConfig(
            r=config["lora"]["r"],
            alpha=config["lora"]["alpha"],
            dropout=config["lora"]["dropout"],
            target_modules=config["lora"]["target_modules"]
        )
        
        model = model_loader.apply_lora_config(lora_config)
        console.print("[green]✓ LoRA configuration applied[/green]")
        
        # Setup swapping if enabled
        if config["swapping"]["enabled"]:
            console.print("\n💾 Setting up dynamic layer swapping...")
            from pocketlora.engine.swapper import DynamicSwapper
            
            swapper = DynamicSwapper(
                model=model,
                swap_dir=config["swapping"]["swap_dir"],
                max_memory_gb=config["swapping"]["max_memory_gb"]
            )
            swapper.enable_swapping(aggressive=config["swapping"]["aggressive"])
            console.print("[green]✓ Dynamic swapping enabled[/green]")
        
        # Load training data
        console.print("\n📂 Loading training data...")
        train_patcher = KnowledgePatcher(
            data_path=config["data"]["train_path"],
            num_workers=config["data"]["preprocessing_num_workers"]
        )
        train_dataset = train_patcher.create_dataset()
        console.print(f"[green]✓ Training data loaded ({len(train_dataset)} samples)[/green]")
        
        # Load evaluation data if provided
        eval_dataset = None
        if config["data"]["eval_path"]:
            console.print("📂 Loading evaluation data...")
            eval_patcher = KnowledgePatcher(config["data"]["eval_path"])
            eval_dataset = eval_patcher.create_dataset()
            console.print(f"[green]✓ Evaluation data loaded ({len(eval_dataset)} samples)[/green]")
        
        # Configure training
        training_config = TrainingConfig(
            learning_rate=config["training"]["learning_rate"],
            batch_size=config["training"]["batch_size"],
            gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
            max_steps=config["training"]["max_steps"],
            warmup_steps=config["training"]["warmup_steps"],
            save_steps=config["training"]["save_steps"],
            eval_steps=config["training"]["eval_steps"],
            logging_steps=config["training"]["logging_steps"],
            gradient_checkpointing=config["training"]["gradient_checkpointing"],
            mixed_precision=config["training"]["mixed_precision"],
            dataloader_num_workers=config["data"]["dataloader_num_workers"],
            output_dir=config["output"]["output_dir"],
            wandb_project=config["logging"]["wandb_project"],
            wandb_run_name=config["logging"]["wandb_run_name"],
        )
        
        # Initialize trainer
        console.print("\n🏋️ Initializing trainer...")
        trainer = Trainer(
            model=model,
            tokenizer=tokenizer,
            config=training_config
        )
        
        # Resume from checkpoint if specified
        if config["output"]["resume_from"]:
            console.print(f"📁 Resuming from checkpoint: {config['output']['resume_from']}")
            trainer.load_checkpoint(config["output"]["resume_from"])
        
        console.print("[green]✓ Trainer initialized[/green]")
        
        # Start training
        console.print(f"\n🚀 [bold green]Starting training...[/bold green]")
        console.print(f"Persona: {config['output']['persona']}")
        console.print(f"Output: {config['output']['output_dir']}\n")
        
        results = trainer.train(train_dataset, eval_dataset)
        
        # Save final adapter
        console.print("\n💾 Saving adapter...")
        trainer.save_adapter(config["output"]["output_dir"])
        
        # Save persona metadata
        persona_metadata = {
            "persona": config["output"]["persona"],
            "model_name": config["model"]["name"],
            "training_config": config,
            "results": results,
            "created_at": torch.utils.data.dataset.datetime.now().isoformat(),
        }
        
        metadata_path = Path(config["output"]["output_dir"]) / "persona_metadata.yaml"
        with open(metadata_path, 'w') as f:
            yaml.dump(persona_metadata, f, default_flow_style=False, indent=2)
        
        # Training completed
        console.print(f"\n🎉 [bold green]Training completed successfully![/bold green]")
        console.print(f"📁 Adapter saved to: {config['output']['output_dir']}")
        console.print(f"📊 Final training loss: {results.get('final_loss', 'N/A')}")
        console.print(f"⏱️  Total training time: {results.get('training_time', 'N/A')}")
        
        if results.get('eval_loss'):
            console.print(f"📈 Final evaluation loss: {results['eval_loss']}")
        
    except KeyboardInterrupt:
        console.print("\n⚠️ [yellow]Training interrupted by user[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n❌ [red]Training failed with error:[/red] {str(e)}")
        logger.exception("Training failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
