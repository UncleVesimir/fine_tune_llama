import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

def load_model(model_name):
    """
    Loads a pre-trained model with 4-bit quantization.

    Args:
        model_name (str): The name of the pre-trained model to load.

    Returns:
        transformers.AutoModelForCausalLM: The loaded and quantized model.
    """
    # Configure quantization
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="float16"
    )

    # Load the model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto"
    )
    model.config.use_cache = True
    return model
