"""
Example script demonstrating PocketLoRA++ usage
Shows loading a model, applying LoRA, training, and inference
"""

import logging
from pathlib import Path
import torch
from transformers import AutoTokenizer

import pocketlora
from pocketlora import ModelLoader, LoRATrainer, LoRAInference, LoRAConfig, TextDataset

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    # Configuration
    model_name = "facebook/opt-125m"  # Small model for example
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path("output/example")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Example training data
    train_texts = [
        "PocketLoRA++ is an efficient implementation of LoRA.",
        "It enables on-device fine-tuning of large language models.",
        "The library supports various model architectures.",
        "Features include quantization and flash attention.",
        "You can easily train custom adapters."
    ]
    
    # Initialize model loader
    logger.info("Loading base model...")
    model_loader = ModelLoader(model_name, device=device)
    
    # Load quantized model
    model, tokenizer = model_loader.load_quantized(bits=4)
    
    # Create LoRA config
    config = LoRAConfig(
        r=16,                     # LoRA rank
        alpha=32,                 # LoRA alpha
        dropout=0.1,
        target_modules=["q_proj", "v_proj"],
        learning_rate=3e-4,
        train_batch_size=2,
        max_steps=100,
        warmup_steps=10,
        save_steps=50
    )
    
    # Create dataset
    dataset = TextDataset(
        texts=train_texts,
        tokenizer=tokenizer,
        max_length=128
    )
    
    # Split dataset
    train_dataset, eval_dataset = dataset.train_test_split(test_size=0.2)
    
    # Initialize trainer
    trainer = LoRATrainer(
        model_loader=model_loader,
        config=config,
        output_dir=output_dir
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset
    )
    
    # Initialize inference
    inference = LoRAInference(
        model_loader=model_loader,
        adapter_path=output_dir / "adapter"
    )
    
    # Generate text
    prompt = "PocketLoRA++ is"
    logger.info(f"\nGenerating completion for: {prompt}")
    
    output = inference.generate(
        prompt,
        max_new_tokens=32,
        temperature=0.7,
        stream=True
    )
    
    print(f"\nGenerated: {output}")
    
    # Get embeddings
    texts = ["Example text for embedding"]
    embeddings = inference.embed_text(texts)
    print(f"\nEmbedding shape: {embeddings.shape}")
    
    # Chat example
    history = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "What is LoRA?"},
    ]
    
    logger.info("\nStarting chat...")
    response = inference.chat(
        history=history,
        stream=True
    )
    
    print(f"\nAssistant: {response}")

if __name__ == "__main__":
    main()
