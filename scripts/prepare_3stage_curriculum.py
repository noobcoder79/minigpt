
import os
import sys
import random
import multiprocessing
from datasets import load_dataset, load_from_disk, concatenate_datasets, Dataset, IterableDataset
from transformers import AutoTokenizer

RAW_DATA_PATH = "/workspace/data/raw"
OUTPUT_DIR = "/workspace/attempt2/data/pretrain_3stage"
LOG_DIR = "/workspace/attempt2/logs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

def tokenize_and_save(datasets_dict, output_path, total_samples=1000000, num_proc=8):
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    subsets = []
    samples_per_ds = total_samples // len(datasets_dict)
    
    for name, ds in datasets_dict.items():
        print(f"  [{os.path.basename(output_path)}] Processing {name} ({'streaming' if not hasattr(ds, '__len__') else len(ds)})...")
        
        # Select subset if not streaming
        if hasattr(ds, "__len__") and len(ds) > samples_per_ds:
            ds = ds.select(random.sample(range(len(ds)), samples_per_ds))
        elif not hasattr(ds, "__len__"):
            ds = ds.take(samples_per_ds)

        # Normalize to 'text' column
        def format_fn(x):
            if name == "wikipedia": return {"text": x["text"]}
            if name == "math": return {"text": x["problem"]}
            if name == "reasoning": return {"text": f"Question: {x['question']}\nAnswer: {x['answer']}"}
            if name == "logic":
                choices = "\n".join([f"{l}: {t}" for l, t in zip(x['choices']['label'], x['choices']['text'])])
                return {"text": f"Question: {x['question_stem']}\nChoices:\n{choices}\nAnswer: {x['answerKey']}"}
            if "text" in x: return {"text": x["text"]}
            if "content" in x: return {"text": x["content"]}
            return {"text": str(next(iter(x.values())))}

        # Use num_proc for non-streaming data
        is_streaming = not hasattr(ds, "__len__")
        map_kwargs = {"num_proc": num_proc} if not is_streaming else {}
        
        ds = ds.map(format_fn, remove_columns=ds.column_names if hasattr(ds, "column_names") else None, **map_kwargs)
        
        # Tokenize (batched=True works for both, but num_proc/desc only for non-streaming)
        def tokenize_fn(examples):
            return tokenizer(examples["text"], truncation=True, max_length=1024)
        
        map_kwargs_tok = map_kwargs.copy()
        if not is_streaming:
            map_kwargs_tok["desc"] = f"Tokenizing {name}"
        
        tokenized = ds.map(tokenize_fn, batched=True, remove_columns=["text"], **map_kwargs_tok)
        if isinstance(tokenized, IterableDataset):
            print(f"    - Converting iterable dataset {name} to memory dataset...")
            def gen():
                yield from tokenized
            tokenized = Dataset.from_generator(gen)
            
        subsets.append(tokenized)
    
    print(f"  [{os.path.basename(output_path)}] Interleaving and Shuffling...")
    combined = concatenate_datasets(subsets).shuffle(seed=42)
    combined.save_to_disk(output_path)
    print(f"  [DONE] Saved to {output_path}")

def prepare_stage1():
    print("--- Starting Phase 1: Literacy ---")
    stage1_ds = {
        "english": load_from_disk(os.path.join(RAW_DATA_PATH, "english_full")),
        "instruct": load_from_disk(os.path.join(RAW_DATA_PATH, "instruct_full"))
    }
    tokenize_and_save(stage1_ds, os.path.join(OUTPUT_DIR, "p1_literacy"), total_samples=1500000)

def prepare_stage2():
    # Redirect stdout to a separate file for this process so simple logging doesn't get messed up
    sys.stdout = open(os.path.join(LOG_DIR, "data_prep_stage2.log"), "w", buffering=1)
    sys.stderr = sys.stdout
    print("--- Starting Phase 2: Knowledge ---")
    print("Loading Wikipedia (Non-streaming for speed)...")
    # Using wikimedia/wikipedia with full download (memory mapped)
    # This allows random sampling and faster tokenization with multiprocessing
    wiki = load_dataset("wikimedia/wikipedia", "20231101.en", split='train', streaming=False)
    stage2_ds = {
        "wikipedia": wiki
    }
    # Using 16 procs for faster processing
    tokenize_and_save(stage2_ds, os.path.join(OUTPUT_DIR, "p2_knowledge"), total_samples=1000000, num_proc=24)

def prepare_stage3():
    print("--- Starting Phase 3: Reasoning ---")
    stage3_ds = {
        "math": load_from_disk(os.path.join(RAW_DATA_PATH, "math_full")),
        "reasoning": load_from_disk(os.path.join(RAW_DATA_PATH, "reasoning_full")),
        "logic": load_from_disk(os.path.join(RAW_DATA_PATH, "logic_full"))
    }
    tokenize_and_save(stage3_ds, os.path.join(OUTPUT_DIR, "p3_reasoning"), total_samples=1500000)

def main():
    print("Launching Parallel 3-Stage Curriculum Data Preparation...")
    
    processes = [
        multiprocessing.Process(target=prepare_stage1),
        multiprocessing.Process(target=prepare_stage2),
        multiprocessing.Process(target=prepare_stage3)
    ]
    
    for p in processes:
        p.start()
        
    for p in processes:
        p.join()
        
    print("\n[SUCCESS] All 3 stages are prepared and saved to disk.")

if __name__ == "__main__":
    main()
