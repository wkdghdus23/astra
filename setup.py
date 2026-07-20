"""
ASTRA Package Setup
===================

This setup script configures the ASTRA package for installation and distribution.
ASTRA is a unified Python package that implements both BERT-based and GPT-based models 
for molecular property prediction and generation.

Package Features
---------------
- Unified interface for BERT and GPT models
- Support for SMILES-based molecular data
- Tasks: MLM, CausalLM, Downstream Regression, Embedding Tuning, Prediction
- Integrated tokenizer and data handling

Installation
------------
To install ASTRA, use pip:

    pip install -e .

Requirements
------------
- Python 3.12 or higher
- PyTorch 2.7.0
- Transformers 4.57.1
- Other dependencies specified in install_requires

Usage
-----
After installation, the package can be used as a Python module or through the command line:

    astra_task --help
    astra_loop --help
"""

from setuptools import setup, find_packages

import os
# Use a relative path if README.md is in the parent directory
readme_path = os.path.join(os.path.dirname(__file__), "README.md")
if os.path.exists(readme_path):
    with open(readme_path, "r", encoding="utf-8") as fh:
        long_description = fh.read()
else:
    long_description = "Unified package for Chemical Language Models (BERT & GPT)"

setup(
    name="astra",
    version="1.0.0",
    author="Ho Yeon Jang",
    author_email="wkdghdus23@gmail.com",
    maintainer="Artificial Intelligence & Energy Materials Group",
    description="Unified package for Chemical Language Models (BERT & GPT)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="",  # Add repository URL if available
    packages=find_packages(),
    python_requires=">=3.12",
    install_requires=[
        "torch==2.7.0",
        "transformers==4.57.1",
        "pandas>=2.2.2",
        "numpy>=1.24.3",
        "tqdm>=4.67.0",
        "ase>=3.27.0",
        "rdkit>=2025.9.3",
    ],
    classifiers=[
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Environment :: Console",
        "Framework :: PyTorch",
        "Natural Language :: English",
    ],
    entry_points={
        "console_scripts": [
            "astra_task=astra.main_task:main",  # Command-line interface
            "astra_loop=astra.main_loop:main",
        ],
    },
    keywords="bert gpt transformer molecular chemistry ai machine-learning generative-models",
    license="MIT",
    zip_safe=False,
)
