
import os
import random
from datasets import load_from_disk, concatenate_datasets
from transformers import AutoTokenizer

RAW_DATA_PATH = "/workspace/data/raw"
OUTPUT_DIR = "/workspace/attempt2/data/pretrain"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def tokenize_and_save(datasets_dict, output_path, total_samples=1000000):
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    subsets = []
    # Simplified mixing: equal parts of available datasets in the dict
    samples_per_ds = total_samples // len(datasets_dict)
    
    for name, ds in datasets_dict.items():
        print(f"  Processing {name} ({len(ds)} samples)...")
        if len(ds) > samples_per_ds:
            ds = ds.select(random.sample(range(len(ds)), samples_per_ds))
        
        # Normalize to 'text' column
        if name == "code": 
            text_col = "code" if "code" in ds.column_names else "content" if "content" in ds.column_names else "text"
            if text_col != "text": ds = ds.rename_column(text_col, "text")
        elif name == "math":
            text_col = "problem" if "problem" in ds.column_names else "text"
            if text_col != "text": ds = ds.rename_column(text_col, "text")
        elif name == "logic":
            # Logic (OpenBookQA) has question_stem and choices
            def format_logic(x):
                choices = "\n".join([f"{l}: {t}" for l, t in zip(x['choices']['label'], x['choices']['text'])])
                return {"text": f"Question: {x['question_stem']}\nChoices:\n{choices}\nAnswer: {x['answerKey']}"}
            ds = ds.map(format_logic, remove_columns=ds.column_names)
        elif name == "reasoning":
            ds = ds.map(lambda x: {"text": f"Question: {x['question']}\nAnswer: {x['answer']}"}, remove_columns=ds.column_names)
        
        # If it's something else like 'english' or 'instruct', and doesn't have 'text', find a fallback
        if "text" not in ds.column_names:
            possible_cols = ds.column_names
            print(f"    [WARN] No 'text' col in {name}. Choices: {possible_cols}")
            if "content" in possible_cols:
                ds = ds.rename_column("content", "text")
            elif len(possible_cols) > 0:
                ds = ds.rename_column(possible_cols[0], "text")

        # Final Tokenization
        def tokenize_fn(examples):
            return tokenizer(examples["text"], truncation=True, max_length=1024)
        
        tokenized = ds.map(tokenize_fn, batched=True, remove_columns=ds.column_names, desc=f"Tokenizing {name}")
        subsets.append(tokenized)
    
    print("  Interleaving and Shuffling...")
    combined = concatenate_datasets(subsets).shuffle(seed=42)
    combined.save_to_disk(output_path)
    print(f"  [DONE] Saved to {output_path}")

def prepare_curriculum():
    # Stage 1: Basics (English + Instructions)
    print("\n--- Preparing Stage 1: Basics ---")
    stage1_ds = {
        "english": load_from_disk(os.path.join(RAW_DATA_PATH, "english_full")),
        "instruct": load_from_disk(os.path.join(RAW_DATA_PATH, "instruct_full"))
    }
    tokenize_and_save(stage1_ds, os.path.join(OUTPUT_DIR, "pretrain_basics"), total_samples=500000)
    
    # Stage 2: Advanced (All technical data)
    print("\n--- Preparing Stage 2: Advanced ---")
    stage2_ds = {
        "english": load_from_disk(os.path.join(RAW_DATA_PATH, "english_full")),
        "math": load_from_disk(os.path.join(RAW_DATA_PATH, "math_full")),
        "reasoning": load_from_disk(os.path.join(RAW_DATA_PATH, "reasoning_full")),
        "logic": load_from_disk(os.path.join(RAW_DATA_PATH, "logic_full"))
    }
    # Check for code (codeparrot is often huge and named differently)
    code_path = os.path.join(RAW_DATA_PATH, "code_full")
    if os.path.exists(code_path):
        stage2_ds["code"] = load_from_disk(code_path)
    
    tokenize_and_save(stage2_ds, os.path.join(OUTPUT_DIR, "pretrain_full"), total_samples=1000000)

if __name__ == "__main__":
    prepare_curriculum()
