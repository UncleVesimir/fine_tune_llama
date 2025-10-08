from peft import LoraConfig

def get_peft_config():
    """
    Returns the PEFT LoRA configuration.

    Returns:
        peft.LoraConfig: The LoRA configuration.
    """
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        bias="none",
        target_modules=['q_proj', 'k_proj', 'down_proj', 'v_proj', 'gate_proj'],
        lora_dropout=0.05,
        task_type="CAUSAL_LM"
    )
    return peft_config
