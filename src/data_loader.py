import torch
from datasets import load_dataset
from transformers import AutoTokenizer

def load_and_prepare_data(dataset_name, model_name, sample_size=1000):
    """
    Loads a dataset, shuffles it, selects a subset, and tokenizes it.

    Args:
        dataset_name (str): The name of the dataset to load from the Hugging Face Hub.
        model_name (str): The name of the pre-trained model to use for tokenization.
        sample_size (int): The number of samples to select from the dataset.

    Returns:
        datasets.Dataset: The prepared and tokenized dataset.
    """
    # Load the dataset
    dataset = load_dataset(dataset_name)
    full_training_dataset = dataset["train"]

    # Shuffle and select a subset
    shuffled = full_training_dataset.shuffle(seed=42)
    training_dataset = shuffled.select(range(sample_size))

    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Define the data construction function
    def construct_datapoint(x):
        comb = x['input'] + x['output']
        return tokenizer(comb, padding=True)

    # Map the dataset
    training_dataset = training_dataset.map(construct_datapoint)
    return training_dataset, tokenizer
