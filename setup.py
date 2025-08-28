"""
PocketLoRA++ Setup Script
"""

from setuptools import setup, find_packages

setup(
    name="pocketlora",
    version="0.1.0",
    author="Pranav",
    description="Efficient on-device LoRA fine-tuning",
    long_description="Efficient on-device LoRA fine-tuning framework",
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/pocketlora-plus",
    project_urls={
        "Bug Tracker": "https://github.com/your-org/pocketlora-plus/issues",
        "Documentation": "https://pocketlora-plus.readthedocs.io/",
        "Source": "https://github.com/your-org/pocketlora-plus",
    },
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "peft>=0.5.0",
        "accelerate>=0.21.0",
        "bitsandbytes>=0.41.0",
        "safetensors>=0.3.1",
        "numpy>=1.24.0",
        "tqdm>=4.65.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "sentencepiece>=0.1.99",
        "protobuf>=4.23.0"
    ],
    python_requires=">=3.8",
)
