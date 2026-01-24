# Research Report: Training a Small Language Model (SLM) from Scratch
**Date:** January 23, 2026
**Project:** Empire79 Self-Chat (Attempt 2)
**Model Architecture:** GPT-2 Medium (355M Parameters)
**Objective:** Train a language model from scratch to follow instructions and answer questions across multiple domains, using a curriculum learning strategy.

---

## 2. Methodology & Strategy

### 2.1. Model Selection
We selected **GPT-2 Medium (355M parameters)**.
*   **Reasoning:** Small enough to train quickly on available hardware (RTX 4090 / A6000 equivalent) but large enough to demonstrate meaningful learning capacity compared to the 124M "Small" variant.
*   **Architecture:** 24 layers, 1024 hidden size, 16 attention heads.

### 2.2. The 3-Stage Curriculum (Pre-Training)
Instead of feeding random data, we designed a structured **Curriculum Learning** approach to mimic human learning:

*   **Stage 1: Literacy (Steps 0 - 20,000)**
    *   **Goal:** Teach the model basic English grammar, sentence structure, and vocabulary.
    *   **Data Source:** Simple Wikipedia articles, children's stories, basic text.
    *   **Outcome:** The model learned to form coherent sentences but lacked factual depth.

*   **Stage 2: Knowledge (Steps 20,000 - 50,000)**
    *   **Goal:** Inject raw facts and world knowledge.
    *   **Data Source:** Dense Wikipedia dumps, scientific articles, history texts.
    *   **Outcome:** The model memorized significant facts (e.g., capitals, authors, planets) but couldn't "use" them to answer questions yet.

*   **Stage 3: Reasoning (Steps 50,000 - 75,000)**
    *   **Goal:** Teach logic, math, and complex relationships.
    *   **Data Source:** Math problems (GSM8K), code snippets (Python), logic puzzles.
    *   **Outcome:** This stage was **aggressive**. The model overfit to the format of math problems, leading to a "Math Bias" where it tried to solve non-math questions as equations.

### 2.3. Instruction Fine-Tuning (Post-Training)
After pre-training, the model could predict the next word but couldn't follow instructions. We implemented a 2-phase fine-tuning strategy:

*   **Phase 1: Basics (5,000 Steps)**
    *   **Focus:** Simple Q&A formats (`### Instruction: ... ### Response: ...`).
    *   **Result:** The model stopped outputting random text and started respecting the Q&A format.

*   **Phase 2: Advanced (15,000 Steps)**
    *   **Focus:** Complex reasoning, multi-step explanations, and creative writing.
    *   **Result:** The model recovered some fluidity but struggled to integrate the "Math" knowledge from Stage 3 with the "Language" from Stage 1.

---

## 3. Findings & Observations

### 3.1. Successes
1.  **Grammar & Syntax:** The model achieved excellent linguistic stability. It generates fluent, grammatically correct English paragraphs.
2.  **General Knowledge Retention:** Stage 2 was highly successful. The model consistently answers trivia correctly:
    *   *"The capital of France is Paris."*
    *   *"Jupiter is the largest planet."*
    *   *"Romeo and Juliet was written by William Shakespeare."*
3.  **Format Adherence:** The instruction fine-tuning successfully taught the model to act as an assistant. It does not ramble indefinitely and stops generating when the answer is complete.

### 3.2. Failures & Challenges
1.  **Catastrophic Forgetting (Math):**
    *   **Observation:** During the final fine-tuning phase, the model "forgot" how to perform basic arithmetic.
    *   **Example:** When asked `10 * 5`, it outputs text explanation attempts rather than the number `50`.
    *   **Cause:** The fine-tuning dataset was likely dominated by text/prose, causing the model to overwrite the specialized "math neurons" it developed in Stage 3.
2.  **Hallucinations:**
    *   **Observation:** When the model doesn't know an answer, it invents plausible-sounding but incorrect facts (e.g., naming incorrect inventors or dates).
    *   **Cause:** A known limitation of smaller models (355M) which lack the capacity to store vast amounts of "long-tail" knowledge.
3.  **Context Drifting:**
    *   **Observation:** In longer answers, the model starts strong but eventually loses the thread of the topic.
    *   **Cause:** Limited context tracking capabilities in the GPT-2 architecture compared to modern Llama/Mistral architectures.

---

## 4. Conclusion & Recommendations

### 4.1. Conclusion
We successfully proved that a **355M parameter model** can be trained from scratch to become a coherent, fact-aware chatbot. The **Curriculum Learning** strategy effectively layered capabilities (Literacy -> Knowledge -> Reasoning). However, the final fine-tuning stage was too aggressive in switching domains, leading to the loss of mathematical abilities.

### 4.2. Strategies for Improvement (Attempt 3)
1.  **Replay Buffers:** during fine-tuning, mix in 10-20% of the pre-training data (Math/Facts) to maintain those skills while learning instruction following.
2.  **Modern Architecture:** Switch from GPT-2 to **TinyLlama (1.1B)** or **Qwen (1.5B)**. These architectures use SwiGLU activations and RoPE embeddings, which are significantly better at reasoning and retention.
3.  **Parameter-Efficient Fine-Tuning (PEFT/LoRA):** Instead of updating all weights (which causes forgetting), freeze the model and train low-rank adapters. This preserves the base knowledge while adapting the style.

---
