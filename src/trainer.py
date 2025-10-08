import math
import transformers
from types import SimpleNamespace
from peft import (
    get_peft_model,
    prepare_model_for_kbit_training
)
from transformers import TrainerCallback
from transformers.trainer_utils import TrainingArguments, TrainerState, TrainerControl

from eval import PlottingCallback, compute_metrics

def train_model(model, training_dataset, eval_dataset, tokenizer, peft_config):
    """
    Sets up and runs the training process.

    Args:
        model (transformers.AutoModelForCausalLM): The model to be trained.
        training_dataset (datasets.Dataset): The dataset to train on.
        eval_dataset (datasets.Dataset): The dataset to evaluate on.
        tokenizer (transformers.AutoTokenizer): The tokenizer to use.
        peft_config (peft.LoraConfig): The PEFT configuration.
    """
    # Prepare the model for k-bit training
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, peft_config)

    # Configure generation settings
    generation_configuration = model.generation_config
    generation_configuration.pad_token_id = tokenizer.eos_token_id
    generation_configuration.eos_token_id = tokenizer.eos_token_id
    generation_configuration.max_new_tokens = 256
    generation_configuration.temperature = 0.7
    generation_configuration.top_p = 0.9
    generation_configuration.do_sample = True

    # Set up training arguments
    train_arguments = transformers.TrainingArguments(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        learning_rate=2e-4,
        fp16=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        output_dir="fine_tuning",
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
    )

    # Create the trainer
    trainer = transformers.Trainer(
        model=model,
        train_dataset=training_dataset,
        eval_dataset=eval_dataset,
        data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False),
        args=train_arguments,
        compute_metrics=compute_metrics,
        callbacks=[PlottingCallback()],
    )

    # Disable cache for training
    model.config.use_cache = False

    # Train the model
    history = trainer.train()

    # Save the final model
    final_model_path = f"{train_arguments.output_dir}/final"
    trainer.save_model(final_model_path)
    print(f"Final model adapter saved to {final_model_path}")

    print("\n--- Final Evaluation Results ---")
    # The last log entry will be the final evaluation results.
    print(trainer.state.log_history[-1])
