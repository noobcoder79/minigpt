# Empire79 Self-Chat Project (Attempt 2)

**Principal Investigator:** Noob Coder

This project explores the limits of small language models (355M parameters) using a 3-stage **Curriculum Learning** strategy (Literacy → Knowledge → Reasoning).

## 🚀 Quick Start

### 1. **Initialization**
Ensure you have Python 3.10+ and a GPU with at least 24GB VRAM (e.g., RTX 3090/4090).

```bash
# Clone the repository
git clone <repo_url>
cd empire79/runpod-self-gpt/attempt2

# Install dependencies
pip install torch transformers datasets accelerate python-dotenv

# Setup Environment Variables
# Create a .env file with your Gemini API keys for evaluation
echo "GEMINI_KEYS=your_key_1,your_key_2" > .env
```

### 2. **Data Preparation**
Prepare the curriculum dataset (this scripts generates the 3-stage data):
```bash
python scripts/prepare_3stage_curriculum.py
```

### 3. **Start Training**
Run the training script (Production Config):
```bash
python train.py
```

To run in background:
```bash
nohup python train.py > logs/training/train.log 2>&1 &
```

### 4. **Fine-Tuning**
After pre-training completes, run the fine-tuning script to adapt the model for instructions:
```bash
python finetune.py
```

### 5. **Evaluation**
Run the 100-question benchmark:
```bash
python run_inference_100.py
```
> **Results Location:** The benchmark outputs are saved to `attempt2/results/final_benchmark_100.txt`.

---

## 📂 File Structure

```
runpod-self-gpt/attempt2/
├── config.py                    # Hyperparameters for 355M model
├── train.py                     # Main pre-training loop (Curriculum Learning)
├── finetune.py                  # Instruction fine-tuning script
├── run_inference_100.py         # Benchmark evaluation script
├── gemini_eval.py               # Automated grading logic using Gemini API
├── .env                         # API keys configuration
├── scripts/
│   ├── prepare_3stage_curriculum.py  # Data generation script
│   └── ...
├── results/
│   └── final_benchmark_100.txt  # 🚩 Final benchmark evaluation outputs
└── logs/                        # Training/Fine-tuning logs
```

---

## 💻 Hardware Used

*   **GPU:** NVIDIA RTX 4090 / A6000 (24GB VRAM)
*   **RAM:** 64GB System RAM
*   **Storage:** NVMe SSD (Required for fast data streaming)
*   **Training Time:** ~4 Hours (75k Pre-train steps + 20k Fine-tune steps)

---

## 📊 Results Summary

We trained a **GPT-2 Medium (355M)** model from scratch.

| Domain | Score | Status | Notes |
| :--- | :--- | :--- | :--- |
| **General Knowledge** | **60%** | ✅ Success | Good recall of capitals, authors, and facts. |
| **English Syntax** | **Pass** | ✅ Success | Fluent sentence generation and formatting. |
| **Math & Logic** | **0%** | ❌ Failed | **Catastrophic Forgetting**: The model completely lost arithmetic ability during fine-tuning. |
| **Coding** | **20%** | ⚠️ Weak | Can mimic code structure but logic is broken. |

### 🔍 Key Insight: "Math Amnesia"
The model successfully learned math in Stage 3 of pre-training but "overwrote" those weights during the instruction fine-tuning phase. This confirms that **355M parameters is likely too small** to hold distinct "Logic" and "Language" capabilities without techniques like **Replay Buffers** or **LoRA**.

For full details, see [Final_report.md](./Final_report.md).
