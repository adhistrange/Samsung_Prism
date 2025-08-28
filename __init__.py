"""
PocketLoRA++ - Efficient on-device LoRA fine-tuning
"""

__version__ = "0.1.0"

import logging
import warnings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

logger = logging.getLogger(__name__)

# Core imports
from .engine.model_loader import ModelLoader
from .engine.trainer import LoRATrainer
from .engine.inference import LoRAInference
from .config.lora_config import LoRAConfig
from .data.dataset import TextDataset, InstructionDataset, DataCollator

__all__ = [
    "ModelLoader",
    "LoRATrainer", 
    "LoRAInference",
    "LoRAConfig",
    "TextDataset",
    "InstructionDataset",
    "DataCollator"
]

# High-level API
class PocketLoRA:
    """
    High-level API for PocketLoRA++ fine-tuning
    
    Example:
        >>> pocket = PocketLoRA("microsoft/DialoGPT-medium")
        >>> pocket.load_data("training_data.jsonl.gz")
        >>> pocket.train(output_dir="./my_adapter", max_steps=1000)
        >>> response = pocket.generate("Hello!")
    """
    
    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        quantization: str = "8bit",
        enable_swapping: bool = False,
        swap_dir: str = "./swap_cache",
        training_config: Optional[TrainingConfig] = None,
        lora_config: Optional[LoRAConfig] = None
    ):
        """Initialize PocketLoRA++ with model and configuration"""
        self.model_name = model_name
        self.device = device
        self.quantization = quantization
        self.enable_swapping = enable_swapping
        self.swap_dir = swap_dir
        
        # Set default configs
        self.training_config = training_config or TrainingConfig()
        self.lora_config = lora_config or LoRAConfig()
        
        # Initialize components
        self.loader = ModelLoader(model_name, device)
        self.model = None
        self.tokenizer = None
        self.trainer = None
        self.data_patcher = None
        
        logger.info(f"Initialized PocketLoRA++ for model: {model_name}")
        
    def load_model(self, **kwargs):
        """Load and prepare model for training"""
        if self.quantization == "none":
            self.model, self.tokenizer = self.loader.load_model(**kwargs)
        else:
            bits = 8 if self.quantization == "8bit" else 4
            self.model, self.tokenizer = self.loader.load_quantized(bits=bits, **kwargs)
        
        # Apply LoRA configuration
        self.model = self.loader.apply_lora_config(self.lora_config)
        
        # Setup swapping if enabled
        if self.enable_swapping:
            from .engine.swapper import DynamicSwapper
            swapper = DynamicSwapper(
                self.model,
                self.swap_dir,
                max_memory_gb=8.0
            )
            swapper.enable_swapping()
        
        logger.info("Model loaded and configured successfully")
        
    def load_data(self, data_path: str, **kwargs):
        """Load training data from knowledge patches"""
        self.data_patcher = KnowledgePatcher(data_path, **kwargs)
        logger.info(f"Data loaded from: {data_path}")
        
    def train(
        self,
        output_dir: str,
        data_path: str = None,
        eval_data: str = None,
        **kwargs
    ):
        """Train the model with LoRA fine-tuning"""
        # Load model if not already loaded
        if self.model is None:
            self.load_model()
            
        # Load data if path provided
        if data_path:
            self.load_data(data_path)
            
        if self.data_patcher is None:
            raise ValueError("No training data loaded. Call load_data() first.")
            
        # Create trainer
        self.trainer = Trainer(
            self.model,
            self.tokenizer,
            self.training_config
        )
        
        # Prepare datasets
        train_dataset = self.data_patcher.create_dataset()
        eval_dataset = None
        if eval_data:
            eval_patcher = KnowledgePatcher(eval_data)
            eval_dataset = eval_patcher.create_dataset()
        
        # Train the model
        results = self.trainer.train(train_dataset, eval_dataset)
        
        # Save adapter
        self.trainer.save_adapter(output_dir)
        
        logger.info(f"Training completed. Adapter saved to: {output_dir}")
        return results
        
    def generate(
        self,
        input_text: str,
        max_length: int = 512,
        temperature: float = 0.7,
        **kwargs
    ) -> str:
        """Generate text using the fine-tuned model"""
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() or train() first.")
            
        # Tokenize input
        inputs = self.tokenizer.encode(input_text, return_tensors="pt")
        if torch.cuda.is_available() and self.device != "cpu":
            inputs = inputs.cuda()
            
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                **kwargs
            )
        
        # Decode output
        response = self.tokenizer.decode(
            outputs[0][inputs.shape[1]:],
            skip_special_tokens=True
        )
        return response.strip()

# Version info
def get_version_info() -> Dict[str, str]:
    """Get version information for PocketLoRA++ and dependencies"""
    import sys
    
    info = {
        "pocketlora": __version__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
    }
    
    try:
        import bitsandbytes
        info["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        info["bitsandbytes"] = "not installed"
        
    try:
        import flash_attn
        info["flash_attn"] = flash_attn.__version__
    except ImportError:
        info["flash_attn"] = "not installed"
        
    return info

# Export main classes and functions
__all__ = [
    # Main API
    "PocketLoRA",
    
    # Core components
    "ModelLoader",
    "Trainer", 
    "ModelEvaluator",
    "KnowledgePatcher",
    "PersonaVault",
    "PersonaApplier",
    
    # Configurations
    "TrainingConfig",
    "LoRAConfig", 
    "SwappingConfig",
    
    # Utilities
    "get_version_info",
    "FLASH_ATTENTION_AVAILABLE",
]

# Module-level constants
DEFAULT_MODEL_NAME = "microsoft/DialoGPT-medium"
SUPPORTED_MODEL_TYPES = [
    "gpt2", "opt", "llama", "mistral", "gemma", "qwen",
    "phi", "falcon", "bloom", "gpt_neox"
]

SUPPORTED_QUANTIZATION = ["none", "4bit", "8bit", "16bit"]
DEFAULT_LORA_RANK = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_MAX_MEMORY_GB = 8.0

logger.info(f"PocketLoRA++ v{__version__} initialized successfully")
