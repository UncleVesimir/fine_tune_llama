import torch
from data_loader import load_and_prepare_data
from model_loader import load_model
from peft_config import get_peft_config
from trainer import train_model

# Define constants
DATASET_NAME = "ChrisHayduk/Llama-2-SQL-and-Code-Dataset"
MODEL_NAME = "NousResearch/Llama-2-7b-hf"

def main():
    """
    Main function to run the fine-tuning pipeline.
    """
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load and prepare data
    dataset, tokenizer = load_and_prepare_data(DATASET_NAME, MODEL_NAME)

    # Split the dataset for training and evaluation
    split_dataset = dataset.train_test_split(test_size=0.1, shuffle=True, seed=42)
    training_dataset = split_dataset['train']
    eval_dataset = split_dataset['test']

    # Load model
    model = load_model(MODEL_NAME)

    # Get PEFT config
    peft_config = get_peft_config()

    # Train the model
    train_model(model, training_dataset, eval_dataset, tokenizer, peft_config)

if __name__ == "__main__":
    main()
