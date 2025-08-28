#!/usr/bin/env python3
"""
PocketLoRA++ Merge CLI
Command-line interface for merging multiple LoRA adapters
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import List, Optional, Dict, Any
import yaml
import torch
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pocketlora.persona.merge import PersonaMerger
from pocketlora.persona.vault import PersonaVault
from pocketlora.engine.model_loader import ModelLoader
from pocketlora.utils import setup_logging

# Setup console
console = Console()
logger = logging.getLogger(__name__)

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="PocketLoRA++ Merge CLI - Merge multiple LoRA adapters",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic merge with equal weights
  python -m pocketlora.cli.merge \\
    --adapters ./adapters/casual ./adapters/technical \\
    --output ./adapters/balanced

  # Weighted merge
  python -m pocketlora.cli.merge \\
    --adapters ./adapters/casual ./adapters/technical ./adapters/formal \\
    --weights 0.5 0.3 0.2 \\
    --output ./adapters/custom \\
    --name "Custom Blend"

  # SVD merge for compression
  python -m pocketlora.cli.merge \\
    --adapters ./adapters/adapter1 ./adapters/adapter2 \\
    --output ./adapters/compressed \\
    --strategy svd \\
    --target_rank 8
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--adapters",
        type=str,
        nargs="+",
        required=True,
        help="List of adapter directories to merge"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for merged adapter"
    )
    
    # Optional arguments
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        help="Merge weights for each adapter (must match number of adapters)"
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["weighted_average", "svd", "task_arithmetic", "ties"],
        default="weighted_average",
        help="Merge strategy (default: weighted_average)"
    )
    parser.add_argument(
        "--name",
        type=str,
        help="Name for the merged adapter"
    )
    parser.add_argument(
        "--description",
        type=str,
        help="Description for the merged adapter"
    )
    
    # Strategy-specific parameters
    parser.add_argument(
        "--target_rank",
        type=int,
        default=16,
        help="Target rank for SVD merge (default: 16)"
    )
    parser.add_argument(
        "--density",
        type=float,
        default=0.8,
        help="Density parameter for TIES merge (default: 0.8)"
    )
    parser.add_argument(
        "--lambda_param",
        type=float,
        default=1.0,
        help="Lambda parameter for task arithmetic (default: 1.0)"
    )
    
    # Model parameters
    parser.add_argument(
        "--base_model",
        type=str,
        help="Base model name or path (auto-detected from adapters if not provided)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cuda, cpu) (default: auto)"
    )
    
    # Output options
    parser.add_argument(
        "--save_safetensors",
        action="store_true",
        help="Save in SafeTensors format"
    )
    parser.add_argument(
        "--compress",
        action="store_true",
        help="Compress output adapter"
    )
    
    # Analysis options
    parser.add_argument(
        "--analyze_similarity",
        action="store_true",
        help="Analyze similarity between adapters before merging"
    )
    parser.add_argument(
        "--plot_analysis",
        action="store_true",
        help="Generate analysis plots"
    )
    
    # Validation
    parser.add_argument(
        "--validate_merge",
        action="store_true",
        help="Validate merged adapter after creation"
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Perform dry run without actual merging"
    )
    
    # Logging
    parser.add_argument(
        "--log_level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )

    return parser.parse_args()

def validate_adapters(adapter_paths: List[str]) -> Dict[str, Dict[str, Any]]:
    """Validate adapter directories and extract metadata"""
    adapter_info = {}
    errors = []
    
    for adapter_path in adapter_paths:
        path = Path(adapter_path)
        if not path.exists():
            errors.append(f"Adapter directory not found: {adapter_path}")
            continue
        
        # Check for required files
        adapter_config = path / "adapter_config.json"
        adapter_model = path / "adapter_model.safetensors"
        if not adapter_model.exists():
            adapter_model = path / "adapter_model.bin"
        
        if not adapter_config.exists():
            errors.append(f"adapter_config.json not found in: {adapter_path}")
            continue
        
        if not adapter_model.exists():
            errors.append(f"adapter model file not found in: {adapter_path}")
            continue
        
        # Load metadata
        try:
            import json
            with open(adapter_config) as f:
                config = json.load(f)
            
            metadata_file = path / "persona_metadata.yaml"
            metadata = {}
            if metadata_file.exists():
                with open(metadata_file) as f:
                    metadata = yaml.safe_load(f) or {}
            
            adapter_info[adapter_path] = {
                "config": config,
                "metadata": metadata,
                "safetensors": adapter_model.suffix == ".safetensors",
                "size_mb": adapter_model.stat().st_size / (1024 * 1024)
            }
            
        except Exception as e:
            errors.append(f"Failed to load metadata from {adapter_path}: {e}")
    
    if errors:
        console.print("\n[red]Adapter Validation Errors:[/red]")
        for error in errors:
            console.print(f"  • {error}")
        sys.exit(1)
    
    return adapter_info

def analyze_adapter_compatibility(adapter_info: Dict[str, Dict[str, Any]]) -> bool:
    """Analyze compatibility between adapters"""
    configs = [info["config"] for info in adapter_info.values()]
    
    # Check LoRA configurations
    first_config = configs[0]
    compatible = True
    issues = []
    
    for i, config in enumerate(configs[1:], 1):
        adapter_path = list(adapter_info.keys())[i]
        
        # Check target modules
        if set(config.get("target_modules", [])) != set(first_config.get("target_modules", [])):
            issues.append(f"Different target modules in {adapter_path}")
        
        # Check LoRA rank
        if config.get("r") != first_config.get("r"):
            issues.append(f"Different LoRA rank in {adapter_path}: {config.get('r')} vs {first_config.get('r')}")
        
        # Check task type
        if config.get("task_type") != first_config.get("task_type"):
            issues.append(f"Different task type in {adapter_path}")
    
    if issues:
        console.print("\n[yellow]Compatibility Issues Found:[/yellow]")
        for issue in issues:
            console.print(f"  ⚠️  {issue}")
        
        console.print("\n[yellow]These adapters may not merge correctly.[/yellow]")
        response = console.input("Continue anyway? (y/N): ")
        if response.lower() != 'y':
            sys.exit(1)
        compatible = False
    
    return compatible

def print_adapter_summary(adapter_info: Dict[str, Dict[str, Any]]):
    """Print summary of adapters to be merged"""
    table = Table(title="Adapters to Merge", show_header=True, header_style="bold magenta")
    table.add_column("Path", style="cyan", no_wrap=True)
    table.add_column("Name", style="green")
    table.add_column("Rank", justify="center")
    table.add_column("Target Modules", style="blue")
    table.add_column("Size (MB)", justify="right")
    
    for adapter_path, info in adapter_info.items():
        config = info["config"]
        metadata = info["metadata"]
        
        name = metadata.get("persona", Path(adapter_path).name)
        rank = str(config.get("r", "Unknown"))
        target_modules = ", ".join(config.get("target_modules", []))
        size_mb = f"{info['size_mb']:.1f}"
        
        table.add_row(adapter_path, name, rank, target_modules, size_mb)
    
    console.print(table)

def analyze_adapter_similarity(adapter_paths: List[str], base_model: str) -> Dict[str, float]:
    """Analyze similarity between adapters"""
    console.print("\n🔍 Analyzing adapter similarity...")
    
    # Load base model
    model_loader = ModelLoader(base_model)
    base_model_obj, tokenizer = model_loader.load_model()
    
    # Load adapters
    adapters = []
    for adapter_path in adapter_paths:
        adapter_model, _ = model_loader.load_with_adapter(adapter_path)
        adapters.append(adapter_model)
    
    # Initialize merger for similarity analysis
    merger = PersonaMerger(base_model_obj)
    
    # Compute pairwise similarities
    similarities = {}
    for i in range(len(adapters)):
        for j in range(i + 1, len(adapters)):
            adapter1_name = Path(adapter_paths[i]).name
            adapter2_name = Path(adapter_paths[j]).name
            
            similarity = merger.compute_adapter_similarity(adapters[i], adapters[j])
            similarities[f"{adapter1_name} - {adapter2_name}"] = similarity
    
    # Print similarity matrix
    table = Table(title="Adapter Similarity Matrix", show_header=True, header_style="bold magenta")
    table.add_column("Adapter Pair", style="cyan")
    table.add_column("Similarity", justify="center", style="green")
    table.add_column("Interpretation", style="blue")
    
    for pair, similarity in similarities.items():
        if similarity > 0.8:
            interpretation = "Very Similar"
        elif similarity > 0.6:
            interpretation = "Moderately Similar"
        elif similarity > 0.4:
            interpretation = "Somewhat Similar"
        else:
            interpretation = "Very Different"
        
        table.add_row(pair, f"{similarity:.3f}", interpretation)
    
    console.print(table)
    return similarities

def create_merge_config(args: argparse.Namespace, adapter_info: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Create merge configuration"""
    # Determine weights
    weights = args.weights
    if weights is None:
        # Equal weights
        num_adapters = len(adapter_info)
        weights = [1.0 / num_adapters] * num_adapters
    elif len(weights) != len(adapter_info):
        console.print(f"[red]Error: Number of weights ({len(weights)}) doesn't match number of adapters ({len(adapter_info)})")
        sys.exit(1)
    
    # Normalize weights
    weight_sum = sum(weights)
    weights = [w / weight_sum for w in weights]
    
    # Create config
    config = {
        "adapters": list(adapter_info.keys()),
        "weights": weights,
        "strategy": args.strategy,
        "name": args.name or "merged_adapter",
        "description": args.description or f"Merged adapter using {args.strategy} strategy",
        "output": {
            "path": args.output,
            "format": "safetensors" if args.save_safetensors else "bin",
            "compress": args.compress,
        },
        "strategy_params": {
            "target_rank": args.target_rank,
            "density": args.density,
            "lambda": args.lambda_param,
        },
        "created_at": torch.utils.data.dataset.datetime.now().isoformat(),
    }
    
    return config

def save_merge_metadata(output_dir: Path, config: Dict[str, Any], adapter_info: Dict[str, Dict[str, Any]], results: Dict[str, Any] = None):
    """Save merge metadata"""
    metadata = {
        "config": config,
        "source_adapters": {
            path: {
                "metadata": info["metadata"],
                "config": info["config"],
            }
            for path, info in adapter_info.items()
        },
        "results": results or {},
    }
    
    metadata_path = output_dir / "merge_metadata.yaml"
    with open(metadata_path, "w") as f:
        yaml.dump(metadata, f, default_flow_style=False, indent=2)
    
    logger.info(f"Merge metadata saved to: {metadata_path}")

def main():
    """Main merge function"""
    # Parse arguments
    args = parse_arguments()
    
    # Setup logging
    setup_logging(level=args.log_level)
    
    # Print header
    console.print("\n🔄 [bold blue]PocketLoRA++ Adapter Merge[/bold blue]\n")
    
    # Validate adapters
    adapter_info = validate_adapters(args.adapters)
    print_adapter_summary(adapter_info)
    
    # Check compatibility
    compatible = analyze_adapter_compatibility(adapter_info)
    if not compatible and not args.dry_run:
        console.print("[yellow]⚠️  Proceeding with potentially incompatible adapters[/yellow]")
    
    # Analyze similarity if requested
    if args.analyze_similarity:
        # Auto-detect base model if not provided
        if not args.base_model:
            for info in adapter_info.values():
                if "base_model" in info["metadata"]:
                    args.base_model = info["metadata"]["base_model"]
                    break
        
        if args.base_model:
            similarities = analyze_adapter_similarity(args.adapters, args.base_model)
        else:
            console.print("[yellow]⚠️  Cannot analyze similarity: base model not provided[/yellow]")
    
    # Create merge configuration
    config = create_merge_config(args, adapter_info)
    
    # Create output directory
    output_dir = Path(config["output"]["path"])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.dry_run:
        console.print("\n[yellow]Dry run completed successfully![/yellow]")
        sys.exit(0)
    
    try:
        # Initialize merger
        console.print("\n📦 Loading base model and adapters...")
        
        # Auto-detect base model if not provided
        if not args.base_model:
            for info in adapter_info.values():
                if "base_model" in info["metadata"]:
                    args.base_model = info["metadata"]["base_model"]
                    break
            
            if not args.base_model:
                console.print("[red]Error: Base model not provided and could not be auto-detected[/red]")
                sys.exit(1)
        
        # Load base model
        model_loader = ModelLoader(args.base_model)
        base_model, tokenizer = model_loader.load_model()
        
        # Initialize merger
        merger = PersonaMerger(base_model)
        
        # Load adapters
        adapters = []
        with Progress() as progress:
            task = progress.add_task("Loading adapters...", total=len(args.adapters))
            
            for adapter_path in args.adapters:
                adapter_model, _ = model_loader.load_with_adapter(adapter_path)
                adapters.append(adapter_model)
                progress.advance(task)
        
        console.print("[green]✓ Models loaded successfully[/green]")
        
        # Perform merge
        console.print(f"\n🔄 Merging adapters using {config['strategy']} strategy...")
        
        if config["strategy"] == "weighted_average":
            merged_model = merger.merge_adapters(adapters, config["weights"])
        elif config["strategy"] == "svd":
            merged_model = merger.merge_svd(adapters, rank=config["strategy_params"]["target_rank"])
        elif config["strategy"] == "task_arithmetic":
            merged_model = merger.merge_task_arithmetic(
                adapters,
                lambda_param=config["strategy_params"]["lambda"]
            )
        elif config["strategy"] == "ties":
            merged_model = merger.merge_ties(
                adapters,
                density=config["strategy_params"]["density"]
            )
        
        console.print("[green]✓ Merge completed successfully[/green]")
        
        # Save merged adapter
        console.print("\n💾 Saving merged adapter...")
        
        save_path = output_dir / f"adapter_model.{config['output']['format']}"
        if config["output"]["format"] == "safetensors":
            merger.save_adapter_safetensors(merged_model, save_path)
        else:
            merger.save_adapter(merged_model, save_path)
        
        # Save metadata
        save_merge_metadata(output_dir, config, adapter_info)
        
        # Validate merge if requested
        if args.validate_merge:
            console.print("\n🔍 Validating merged adapter...")
            validation_results = merger.validate_merged_adapter(merged_model)
            
            if validation_results["valid"]:
                console.print("[green]✓ Merged adapter validation passed[/green]")
            else:
                console.print("[yellow]⚠️  Validation warnings:[/yellow]")
                for warning in validation_results["warnings"]:
                    console.print(f"  • {warning}")
        
        # Generate plots if requested
        if args.plot_analysis:
            console.print("\n📊 Generating analysis plots...")
            merger.plot_merge_analysis(
                adapters,
                merged_model,
                output_dir / "merge_analysis.html"
            )
        
        # Print success message
        console.print(f"\n🎉 [bold green]Merge completed successfully![/bold green]")
        console.print(f"📁 Merged adapter saved to: {output_dir}")
        console.print(f"📋 Configuration and metadata saved")
        
        if args.plot_analysis:
            console.print(f"📊 Analysis plots saved to: {output_dir/'merge_analysis.html'}")
        
    except KeyboardInterrupt:
        console.print("\n⚠️ [yellow]Merge interrupted by user[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n❌ [red]Merge failed with error:[/red] {str(e)}")
        logger.exception("Merge failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
