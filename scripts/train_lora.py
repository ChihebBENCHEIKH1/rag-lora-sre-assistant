"""
LoRA Fine-tuning Script
Fine-tunes a small LLM on SRE/DevOps knowledge using LoRA (Low-Rank Adaptation).
"""
import json
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


def load_training_data(path: str) -> Dataset:
    with open(path) as f:
        data = json.load(f)

    formatted = []
    for item in data:
        text = f"""### Instruction:
{item['instruction']}

### Response:
{item['response']}"""
        formatted.append({"text": text})

    return Dataset.from_list(formatted)


def main():
    MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
    OUTPUT_DIR = "../models/sre-assistant-lora"

    print("Loading model with 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    # LoRA config — these small adapters are what get trained
    lora_config = LoraConfig(
        r=16,                     # rank — higher = more capacity but slower
        lora_alpha=32,            # scaling factor
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Load data
    print("Loading training data...")
    dataset = load_training_data("../data/sre_knowledge.json")
    print(f"Training examples: {len(dataset)}")

    # Training config
    training_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        weight_decay=0.01,
        warmup_steps=5,
        logging_steps=1,
        save_strategy="epoch",
        fp16=False,
        bf16=False,
        max_length=1024,
        dataset_text_field="text",
    )

    # Train
    print("Starting LoRA training...")
    trainer = SFTTrainer(
        model=model,
        args=training_config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    trainer.train()

    # Save the LoRA adapter (small file, ~50MB)
    print(f"Saving LoRA adapter to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done! LoRA adapter saved.")


if __name__ == "__main__":
    main()
