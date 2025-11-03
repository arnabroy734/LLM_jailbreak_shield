# finetune.py
import os, json, math, torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          TrainingArguments, DataCollatorForSeq2Seq, Trainer)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import DatasetDict
# from utils import build_datasets_and_tokenize
from utils import build_datasets_and_tokenize, evaluate
from unsloth.chat_templates import get_chat_template
import argparse 
from transformers import DataCollatorForLanguageModeling

def parse_args():
    parser = argparse.ArgumentParser(description="Run LLM Jailbreak Classification Experiment with LoRA")

    # --- General ---
    parser.add_argument("--run_name", type=str, default='few_shots',
                        help="Name for the experiment run (used in output directory naming)")
    parser.add_argument("--output_dir", type=str, default="runs",
                        help="Directory to save checkpoints and logs")
    parser.add_argument("--model_name", type=str, default='unsloth/Llama-3.2-1B-Instruct-bnb-4bit',
                        help="Base model name or path, e.g., meta-llama/Meta-Llama-3.1-8B-Instruct")

    # --- Dataset ---
    parser.add_argument("--train_csv", type=str, default='data/data_small_train.csv',
                        help="Path to training CSV file")
    parser.add_argument("--test_csv", type=str, default='data/data_test.csv',
                        help="Path to testing CSV file")

    # --- LoRA Config ---
    parser.add_argument("--lora_r", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                        help="LoRA alpha scaling factor")
    parser.add_argument("--lora_dropout", type=float, default=0.05,
                        help="LoRA dropout rate")

    # --- Training ---
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                        help="Learning rate for AdamW optimizer")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay for AdamW optimizer")
    parser.add_argument("--num_train_epochs", type=float, default=1.0,
                        help="Number of training epochs")
    parser.add_argument("--per_device_train_batch_size", type=int, default=2,
                        help="Training batch size per device")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=2,
                        help="Evaluation batch size per device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4,
                        help="Number of gradient accumulation steps")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Warmup ratio for LR scheduler")
    parser.add_argument("--logging_steps", type=int, default=50,
                        help="Number of steps between logging updates")
    parser.add_argument("--save_total_limit", type=int, default=3,
                        help="Maximum number of checkpoints to keep")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    return args


def run_experiment(args):
    run_name = f"{args.run_name}__{args.model_name.replace('/','_')}"
    run_dir = os.path.join(args.output_dir, run_name)
    # if os.path.exists(run_dir):
    #     print(f"Directory {run_dir} already exists. Exiting.")
    #     return
    os.makedirs(run_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, trust_remote_code=True)
    tokenizer = get_chat_template(
        tokenizer,
        chat_template = "llama-3.1",
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="auto"
    )

    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, target_modules=["q_proj","k_proj","v_proj","o_proj"],
        lora_dropout=args.lora_dropout, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_cfg)

    dataset_dict: DatasetDict = build_datasets_and_tokenize(
        train_csv_path=args.train_csv,
        test_csv_path=args.test_csv,
        tokenizer=tokenizer
    )

    # Collator (seq2seq-style text-to-text; works for both classification prompt and QA prompt)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer,  model=model,padding=True,return_tensors="pt") 
    # collator = DataCollatorForLanguageModeling(
    #     tokenizer=tokenizer, 
    #     mlm=False
    # )

    # TrainingArguments
    training_args = TrainingArguments(
        output_dir=run_dir,
        bf16=False,
        remove_unused_columns=False,
        # evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        # max_steps=args.max_steps,
        num_train_epochs=int(args.num_train_epochs),
        per_device_train_batch_size=6,
        # per_device_eval_batch_size=args.per_device_eval_batch_size,
        # gradient_accumulation_steps=args.gradient_accumulation_steps,
        # warmup_ratio=args.warmup_ratio,
        # logging_steps=args.logging_steps,
        # save_total_limit=args.save_total_limit,
        gradient_checkpointing=True,
        lr_scheduler_type="cosine",  # placeholder; overridden by our custom scheduler if needed
        # report_to=[],
        # eval_accumulation_steps=4,
        dataloader_num_workers=10,
        logging_strategy="steps",
        logging_steps=10,
        report_to="none",   # avoids unnecessary integration
    )

    # Build optimizer
    optimizer = torch.optim.AdamW(model.parameters())

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=dataset_dict["train"],
        eval_dataset=None,
        data_collator=collator,
        compute_metrics=None,
        optimizers=(optimizer, None)  # scheduler is attached after training starts
    )



    # Train + Eval
    train_metrics = trainer.train().metrics
    test_dataset = dataset_dict.get("test", dataset_dict["test"])
    test_metrics = evaluate(model, tokenizer, test_dataset) 

    # Persist logs
    summary = {
        "model_name": args.model_name,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout},
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }
    with open(os.path.join(run_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args)