
import os
from datasets import load_from_disk, concatenate_datasets

PROCESSED_DATA_PATH = "/workspace/data/processed/mixed_full"
OUTPUT_DIR = "/workspace/attempt2/data/pretrain"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def split_pretrain_curriculum():
    print(f"Loading full pre-training dataset from {PROCESSED_DATA_PATH}...")
    # NOTE: The processed dataset in 'mixed_full' might not have 'source' or 'category' columns 
    # if they were removed during tokenize_dataset in prepare_data.py.
    # Let's check the columns.
    dataset = load_from_disk(PROCESSED_DATA_PATH)
    print(f"Columns: {dataset.column_names}")
    
    # If no category info remains, we'll split by sequence length or just take first half.
    # But usually, it's better to have shorter samples first.
    
    # Let's count lengths of input_ids
    # This is expensive for 2M samples, let's just take a 30% / 70% split using indices 
    # as they are already shuffled in prepare_data.py.
    
    total = len(dataset)
    stage1_size = int(total * 0.3)
    
    print(f"Splitting into Stage 1 ({stage1_size:,}) and Stage 2 ({total - stage1_size:,})...")
    
    stage1_ds = dataset.select(range(stage1_size))
    stage2_ds = dataset.select(range(stage1_size, total))
    
    stage1_path = os.path.join(OUTPUT_DIR, "pretrain_basics")
    stage2_path = os.path.join(OUTPUT_DIR, "pretrain_full")
    
    stage1_ds.save_to_disk(stage1_path)
    print(f"Saved pretrain basics to {stage1_path}")
    
    stage2_ds.save_to_disk(stage2_path)
    print(f"Saved pretrain full to {stage2_path}")

if __name__ == "__main__":
    split_pretrain_curriculum()
