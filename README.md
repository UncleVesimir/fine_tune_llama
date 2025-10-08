# Llama-2 Fine-Tuning with PEFT and QLoRA

## Overview

This project demonstrates how to efficiently fine-tune a Llama-2 7B model on a custom dataset using modern, memory-saving techniques. It leverages Parameter-Efficient Fine-Tuning (PEFT) with LoRA and 4-bit quantization (QLoRA) to make the fine-tuning process feasible on consumer-grade GPUs.

The fine-tuning is performed on the `ChrisHayduk/Llama-2-SQL-and-Code-Dataset`, adapting the base model for a specific domain like code and SQL generation.

## Fine-Tuning Approach

The core of this project is the **QLoRA** methodology, which combines two powerful techniques:

1.  **4-bit Quantization**: The large pre-trained model (`Llama-2-7b-hf`) is loaded in 4-bit precision using the `bitsandbytes` library. This dramatically reduces the model's memory footprint, from ~28 GB in full precision to under 5 GB.
2.  **Low-Rank Adaptation (LoRA)**: Instead of training all 7 billion parameters of the model, we freeze the base model and inject small, trainable "adapter" matrices into its layers. This technique, provided by the `peft` library, means we only need to train a tiny fraction of the total parameters (typically <1%), which further saves memory and speeds up training.

The Hugging Face `Trainer` API orchestrates the entire process, handling the training loop, evaluation, and checkpointing.

## Setup and Installation

### Prerequisites

- Python 3.12+
- An NVIDIA GPU with CUDA support is highly recommended.
- `uv` package manager. If you don't have it, you can install it with `pip install uv`.

### Installation

This project uses `uv` for fast and reliable dependency management, configured in the `pyproject.toml` file.

1.  **Create a virtual environment:**
    It's best practice to work in a dedicated virtual environment.
    ```bash
    uv venv
    ```

2.  **Activate the environment:**
    - On Windows:
      ```powershell
      .venv\Scripts\Activate.ps1
      ```
    - On macOS/Linux:
      ```bash
      source .venv/bin/activate
      ```

3.  **Install dependencies:**
    The `uv sync` command reads the `pyproject.toml` file and installs all the required packages into your environment.
    ```bash
    uv sync
    ```

## How to Run

Once the dependencies are installed, you can start the fine-tuning process by running the main script:

```bash
python main.py
```

The script will automatically download the model and dataset, prepare them, and begin training. Progress, including training loss and evaluation metrics, will be printed to the console. Model checkpoints will be saved to the `fine_tuning/` directory.