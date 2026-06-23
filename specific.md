# NVIDIA GenAI & ML Foundations — Study Materials

> Sources: NVIDIA Developer Blog, NVIDIA Blogs, CMU ML Blog, Towards Data Science  
> Compiled: 2026-06-02

---

## Table of Contents

1. [Large Language Models (LLMs) — Foundations](#1-large-language-models-llms--foundations)
2. [LLMs for Enterprise Solutions](#2-llms-for-enterprise-solutions)
3. [Retrieval-Augmented Generation (RAG)](#3-retrieval-augmented-generation-rag)
4. [LLM Inference Optimization](#4-llm-inference-optimization)
5. [Trustworthy AI](#5-trustworthy-ai)
6. [Data Exploration & EDA](#6-data-exploration--eda)
7. [Stratified Cross-Validation](#7-stratified-cross-validation)
8. [NVIDIA Tools & Ecosystem](#8-nvidia-tools--ecosystem)
9. [Flashcards / Quick Review](#9-flashcards--quick-review)
10. [Practice Questions](#10-practice-questions)

---

## 1. Large Language Models (LLMs) — Foundations

### What is an LLM?

Large language models (LLMs) are **deep learning algorithms** trained on internet-scale datasets with **hundreds of billions of parameters**. They can read, write, code, draw, and augment human creativity.

### How LLMs Generate Text

- LLMs are **autoregressive** — they generate one token at a time
- Each new token depends on ALL prior tokens in the sequence (contextual dependency)
- This sequential nature makes parallelization challenging during inference

### Memory Requirements

Two main GPU memory costs:

| Component | Description |
|-----------|-------------|
| **Model weights** | Parameters stored in GPU memory. A 7B-param model at FP16 ≈ 14 GB |
| **KV Cache** | Cached key-value attention tensors to avoid redundant computation |

**KV Cache size formula:**

```
Size per token (bytes) = 2 × num_layers × (num_heads × dim_head) × precision_bytes
Total KV cache = batch_size × sequence_length × 2 × num_layers × hidden_size × precision_bytes
```

The factor of 2 accounts for both **K** (key) and **V** (value) matrices.

### Inference Phases

1. **Prefill (prompt processing):** Process all input tokens simultaneously — compute-bound
2. **Decode (token generation):** Generate one token per step — memory-bandwidth-bound

---

## 2. LLMs for Enterprise Solutions

### Key Enterprise Use Cases

- Intelligent virtual assistants / customer service automation
- Automatic issue resolution
- Code generation and review
- Document summarization
- Semantic search

### Strategies for Deploying LLMs at Enterprise Scale

#### A. Prompt Engineering

- Zero-shot, few-shot, chain-of-thought prompting
- Cheapest to implement; no model retraining required
- Limited by context window and model's base knowledge

#### B. Retrieval-Augmented Generation (RAG)

- Connects LLM to live external data via vector databases
- Best for: knowledge-grounded Q&A, up-to-date information (see Section 3)

#### C. Fine-Tuning (PEFT / LoRA)

- Adapt model weights on domain-specific data
- Parameter-Efficient Fine-Tuning (PEFT) reduces cost via LoRA, adapters
- Best for: changing model behavior/style; domain-specific outputs

#### D. Production Optimization

- **Quantization** → smaller memory footprint (FP16 → INT8 → FP8)
- **TensorRT-LLM** → 4.6x speedup on H100 vs A100
- **NVIDIA AI Workbench** → unified platform for managing GenAI projects

### LLMOps Pipeline

```
Data → Prompt Eng. → [Fine-tune if needed] → Inference Optimization → Deployment → Monitoring
```

---

## 3. Retrieval-Augmented Generation (RAG)

### The Core Problem RAG Solves

LLMs have **parameterized knowledge** (frozen at training cutoff). They cannot:

- Access real-time or proprietary information
- Cite specific sources
- Be easily updated without retraining

### How RAG Works — Step by Step

```
User Query
    │
    ▼
[Embedding Model] ──→ Query Vector
    │
    ▼
[Vector Database] ──→ Similarity Search ──→ Retrieved Chunks
    │
    ▼
[Optional: Reranker] ──→ Top-K Relevant Chunks
    │
    ▼
[LLM] ← (Query + Retrieved Context) ──→ Final Answer (with citations)
```

1. User submits a query
2. **Embedding model** converts query to a numeric vector
3. Vector is compared against **vector database** index (cosine similarity / ANN search)
4. Matched documents are retrieved and converted back to text
5. LLM generates an answer combining its parametric knowledge + retrieved context

### Benefits of RAG

| Benefit | Explanation |
|---------|-------------|
| **Reduces hallucination** | Grounds responses in real documents |
| **Citeable sources** | Like footnotes — users can verify claims |
| **No retraining needed** | Hot-swap data sources on the fly |
| **Cost-effective** | 5 lines of code to implement (HuggingFace) |
| **Keeps data current** | Ingest new docs without model updates |

### RAG vs. Fine-Tuning

| | RAG | Fine-Tuning |
|--|-----|-------------|
| **When to use** | Dynamic, current, verifiable data | Fixed style/domain/behavior changes |
| **Cost** | Lower (no retraining) | Higher (GPU training time) |
| **Updatability** | Real-time | Requires retraining |
| **Hallucination risk** | Lower (source-grounded) | Higher (baked-in weights) |

### Key NVIDIA RAG Tools

- **NVIDIA NeMo Retriever** — enterprise-grade semantic retrieval microservice
- **NVIDIA RAPIDS RAFT** — GPU-accelerated vector search
- **NVIDIA Retrieval QA Embedding Model** — specialized for enterprise RAG

---

## 4. LLM Inference Optimization

### Why Inference is Hard

- Memory-bandwidth bound (not just compute bound)
- Dynamic output lengths make batching inefficient
- KV cache grows with sequence length and batch size

### Optimization Categories

---

#### A. Model Optimization (Reduce Size / Compute)

##### Quantization

Reduce numerical precision of weights and/or activations.

```
FP32 (32-bit) → FP16/BF16 (16-bit) → INT8 (8-bit) → FP8 / INT4 (4-bit)
```

| Precision | Memory | Accuracy Trade-off |
|-----------|--------|--------------------|
| FP32 | Baseline | None |
| FP16/BF16 | 0.5× | Negligible |
| INT8 | 0.25× | Small |
| FP8 | 0.25× | Small (NVIDIA H100 optimized) |
| INT4 | 0.125× | Moderate |

**Key insight:** Weights are easier to quantize than activations (activations have outliers).

**Post-Training Quantization (PTQ):** Calibrate with a representative dataset after training.  
**Quantization-Aware Training (QAT):** Train with simulated quantization for better accuracy.

##### Pruning

Remove unnecessary weights (structured or unstructured). Reduces model size but requires careful accuracy evaluation.

##### Knowledge Distillation

Train a smaller "student" model to mimic a larger "teacher" model.

---

#### B. KV Cache Management

##### The Problem: Memory Waste

Static pre-allocation reserves memory for the **maximum sequence length** regardless of actual input size → internal and external fragmentation.

##### Solution: PagedAttention (vLLM)

Inspired by OS virtual memory paging. KV cache is stored in **non-contiguous blocks** (pages), allocated on demand.

- Eliminates memory fragmentation
- Enables larger effective batch sizes
- Foundation of vLLM's serving efficiency

---

#### C. Model Serving Techniques

##### Static Batching (Naive)

- Batch all requests together; wait for ALL to finish
- Problem: short requests wait for longest request → GPU underutilization

##### In-Flight / Continuous Batching

- Server evicts **finished sequences immediately** from the batch
- New requests join the batch mid-execution
- Result: dramatically higher GPU utilization in real workloads

```
Static Batching:    [R1=====][R2=][R3=========]  ← wait for R3
                                                   ← new requests queue
Continuous Batching:[R1=====]  → R4 starts immediately
                        [R2=] → R5 starts immediately
```

##### Speculative Decoding (Speculative Inference)

- Normal LLMs: strictly sequential (token n requires token n-1)
- **Idea:** Use a cheap "draft model" to speculatively predict multiple future tokens
- Main model **verifies all draft tokens in parallel** in one forward pass
- If draft tokens are correct → accept them (free speedup!)
- If wrong → reject from first mismatch, continue normally

```
Draft model predicts:  "in the bus"
Main model verifies:   "in the car"  ← "car" ≠ "bus", reject "bus"
Accept: "in the" → continue from "car"
```

---

#### D. Model Parallelization (Multi-GPU)

When model doesn't fit on one GPU, distribute it:

| Type | How | Trade-off |
|------|-----|-----------|
| **Tensor Parallelism** | Split individual weight matrices across GPUs | High communication overhead between layers |
| **Pipeline Parallelism** | Split model layers into stages across GPUs | Pipeline bubbles (idle GPUs waiting for previous stage) |
| **Data Parallelism** | Copy full model to each GPU; split input batch | Training-time optimization; not directly for inference |

**Microbatching** reduces pipeline bubbles by splitting batches into smaller sub-batches processed continuously.

Available in: **NVIDIA Megatron-LM**, **NeMo Framework**

---

#### Summary: Optimization Decision Tree

```
Is model too large for GPU?
  └─ Yes → Model Parallelism (Tensor/Pipeline)
  └─ No  → Quantization + KV cache optimization
              └─ High throughput needed? → Continuous batching
              └─ Low latency needed?    → Speculative decoding
```

---

## 5. Trustworthy AI

### NVIDIA's Guiding Principles

| Principle | Definition |
|-----------|------------|
| **Safety & Security** | AI systems perform as intended; avoid unintended harm and malicious threats |
| **Fairness** | AI treats all people equitably; avoids perpetuating biases |
| **Transparency** | Make AI understandable; explain in non-technical language how outputs are produced |
| **Privacy** | Comply with privacy laws; meet societal norms for personal data |
| **Accountability** | Clear ownership and responsibility for AI decisions |

> "Trustworthiness is a fundamental property of our technology." — Jensen Huang, NVIDIA CEO

### Methods & Technologies

- **Model Cards++** — Expanded model documentation templates (open source on GitHub: `NVIDIA/Trustworthy-AI`)
- **SteeLM** — Technique for model alignment with human feedback during inference
- **NVIDIA Halos** — Full-stack safety stack for physical AI (autonomous vehicles, robotics): unifies architecture, models, chips, software, tools, and services
- **TAO Toolkit** — Tools to curate and validate unbiased datasets for computer vision

### Responsible AI in Practice

1. **Data governance** — Audit training data for bias; document data provenance
2. **Model evaluation** — Test for fairness across demographic groups
3. **Explainability** — Provide rationale for decisions (especially high-stakes domains)
4. **Human oversight** — Maintain human-in-the-loop for critical decisions
5. **Incident response** — Plan for model failures and adversarial attacks

---

## 6. Data Exploration & EDA

*Source: CMU ML Blog — "Data Exploration"*

### Overview

Data exploration divides into two categories:

1. **Data Preprocessing** (Statistical methods)
2. **Data Visualization** (Dimensionality reduction + plotting)

```
Data Exploration
├── Preprocessing
│   ├── Univariate Analysis
│   ├── Missing Value Treatment
│   ├── Outlier Treatment
│   └── Collinearity Treatment
└── Visualization
    ├── PCA
    ├── t-SNE
    └── UMAP
```

---

### A. Statistical Preprocessing Methods

#### Univariate Analysis

Examine each feature independently:

- **Numerical:** mean, median, std dev, min, max, quartiles, histograms
- **Categorical:** frequency counts, mode, bar charts

#### Missing Value Treatment

Missing values can introduce bias if not handled properly.

| Method | When to Use |
|--------|-------------|
| **Deletion** | Missing Completely at Random (MCAR); small percentage |
| **Imputation** | Known relationships; impute with mean/median/mode |
| **Prediction** | Train a model to predict missing values |

**Warning:** Ignoring missing values can lead to biased models. Example: If males are more likely to skip a survey question, naive deletion biases the dataset toward female responses.

#### Outlier Treatment

An outlier is an observation far from the main distribution — could be an error OR genuine extreme value.

**Detection:**

- Z-score (> 3 standard deviations)
- IQR method (below Q1-1.5×IQR or above Q3+1.5×IQR)
- Box plots

**Treatment Options:**

| Method | Use Case |
|--------|----------|
| **Deletion** | Clear data collection error |
| **Transformation** | Log transform, binning — reduce outlier influence |
| **Imputation** | Artificial outlier; replace with model prediction |
| **Separate Treatment** | Many legitimate outliers; model them separately |

#### Collinearity Treatment

Collinearity = two or more features are highly correlated.

**Why it matters:** Doesn't reduce prediction performance, but destabilizes coefficients — undermines feature importance interpretation.

**Warning Signs:**

1. Theoretically important variable is statistically insignificant
2. Adding/removing a variable causes other coefficients to swing wildly
3. Coefficient sign is opposite to expected direction

**Detection Methods:**

- **Bivariate correlation coefficient** — for pairwise collinearity
- **Variance Inflation Factor (VIF)** — for multicollinearity (multiple variables)
  - VIF > 5–10 indicates problematic collinearity

**Treatment:** Remove one of the correlated features, use PCA, or apply regularization (Ridge/Lasso).

---

### B. Data Visualization & Dimensionality Reduction

#### PCA (Principal Component Analysis)

**Type:** Linear, unsupervised  
**Goal:** Project high-dimensional data onto lower-dimensional axes that maximize variance

**Algorithm:**

1. First PC: direction that maximizes variance of projected data (= minimizes reconstruction error)
2. Each subsequent PC: same criterion, but must be **orthogonal** to all previous PCs

**Properties:**

- Deterministic (always same result)
- Interpretable (each PC is a linear combination of original features)
- Sensitive to scale → **normalize data first**

**Use when:** Linear relationships dominate, interpretability matters, preprocessing for downstream models.

#### t-SNE (t-Distributed Stochastic Neighbor Embedding)

**Type:** Non-linear, unsupervised  
**Goal:** Preserve local neighborhood structure in 2D/3D visualization

**Algorithm:**

1. Model pairwise similarities in high-dimensional space as Gaussian probabilities (P_ij)
2. Model pairwise similarities in low-dimensional space as t-distribution probabilities (Q_ij)
3. Minimize KL divergence KL(P || Q) via gradient descent

**Hyperparameter — Perplexity:**

- Controls the effective number of neighbors considered
- Low perplexity: tight clusters; High perplexity: more global structure
- Typical range: 5–50 (must experiment)

**Limitations:**

- **Non-deterministic** (gradient descent on non-convex objective → different results each run)
- Computationally expensive on large datasets
- Cannot be used for out-of-sample projection

#### UMAP (Uniform Manifold Approximation and Projection)

**Type:** Non-linear, unsupervised  
**Goal:** Preserve both local AND global structure

**Advantages over t-SNE:**

- Faster computation
- Better preserves global structure
- Can be used for out-of-sample projection
- More theoretically grounded (topological data analysis)

#### PCA vs. t-SNE vs. UMAP Comparison

| Property | PCA | t-SNE | UMAP |
|----------|-----|-------|------|
| **Linearity** | Linear | Non-linear | Non-linear |
| **Speed** | Fast | Slow | Medium |
| **Deterministic** | Yes | No | Mostly (with seed) |
| **Global structure** | Good | Poor | Good |
| **Out-of-sample** | Yes | No | Yes |
| **Interpretability** | High | Low | Low |

---

## 7. Stratified Cross-Validation

*Source: Towards Data Science*

### The Problem: Class Imbalance in Splits

In classification tasks — especially with **imbalanced classes** — a random split may not preserve the original class distribution in train/test sets.

**Example:** Dataset has 80% class A, 20% class B. A random split might give:

- Training set: 90% A, 10% B → model doesn't learn class B well
- Test set: 50% A, 50% B → evaluation is unrepresentative

### What is Stratified Sampling?

Ensure each split (train/test) **maintains the same class proportion** as the original dataset.

### Hold-Out Cross-Validation

#### Without Stratification (naive)

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
# Class proportions may differ significantly from original
```

#### With Stratification

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y  # ← key argument
)
# Class proportions now match original dataset
```

### K-Fold Cross-Validation

#### Without Stratification

```python
from sklearn.model_selection import KFold
kf = KFold(n_splits=3)
for train_idx, test_idx in kf.split(X, y):
    # Class proportions vary across folds
```

#### With Stratification (StratifiedKFold)

```python
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=3)
for train_idx, test_idx in skf.split(X, y):
    # Each fold has same class proportions as full dataset
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    # train model, evaluate...
```

### Why Stratified CV Matters

| Scenario | Standard KFold Risk | Stratified KFold |
|----------|--------------------|--------------------|
| Imbalanced classes | High — some folds may have 0 examples of minority class | Proportions preserved |
| Small datasets | High — random chance leads to bad splits | Stable proportions |
| Regression | Less critical (continuous target) | N/A (use KFold) |

**Rule of thumb:** Always use `StratifiedKFold` for classification, especially when class balance is not guaranteed.

### Bias-Variance Tradeoff and K Selection

| K value | Bias | Variance | Compute |
|---------|------|----------|---------|
| K=2 | High | Low | Low |
| K=5 | Medium | Medium | Medium |
| K=10 | Low | High | High |
| K=N (LOOCV) | Lowest | Highest | Very High |

Standard choices: **k=5** or **k=10** (empirically validated tradeoff).

---

## 8. NVIDIA Tools & Ecosystem

### Training & Fine-Tuning

| Tool | Purpose |
|------|---------|
| **NVIDIA NeMo** | End-to-end framework for training and customizing LLMs |
| **Megatron-LM** | Efficient large-scale model training with tensor/pipeline parallelism |
| **NeMo Curator** | Data curation pipeline for LLM training |

### Inference & Deployment

| Tool | Purpose |
|------|---------|
| **TensorRT-LLM** | Open-source inference optimization library; 4.6× speedup on H100 vs A100; supports FP8, in-flight batching, speculative decoding |
| **NVIDIA Dynamo (Triton)** | Multi-model serving across frameworks and hardware |
| **NeMo Retriever** | Enterprise-grade RAG microservice |

### Development & Productivity

| Tool | Purpose |
|------|---------|
| **AI Workbench** | Unified platform for managing and deploying GenAI projects |
| **RAPIDS RAFT** | GPU-accelerated vector search for RAG applications |

### Key Models

| Model | Notes |
|-------|-------|
| **Nemotron** | NVIDIA's family of optimized LLMs |
| **Llama (NVIDIA-optimized)** | Meta's Llama with NVIDIA TensorRT-LLM configs |

---

## 9. Flashcards / Quick Review

### LLMs

**Q: What are the two main contributors to GPU memory during LLM inference?**  
A: Model weights + KV cache

**Q: What does "autoregressive" mean for LLMs?**  
A: Each output token is generated sequentially, depending on all prior tokens

**Q: What is the difference between prefill and decode phases?**  
A: Prefill processes all input tokens at once (compute-bound); decode generates one token per step (memory-bandwidth-bound)

**Q: What is quantization?**  
A: Reducing numerical precision of weights/activations (e.g., FP32→INT8) to reduce memory and increase speed

**Q: What is in-flight batching?**  
A: A serving technique where completed sequences are immediately evicted from the batch and new requests join mid-execution, maximizing GPU utilization

**Q: How does speculative decoding work?**  
A: A cheap draft model predicts multiple future tokens; the main model verifies them in parallel, accepting correct ones and rejecting from first mismatch

**Q: What is PagedAttention?**  
A: KV cache management inspired by OS paging — stores cache in non-contiguous blocks to eliminate memory fragmentation

### RAG

**Q: What problem does RAG solve?**  
A: Grounds LLM responses in current, specific external data; reduces hallucination; enables source citations

**Q: What is an embedding?**  
A: A numeric vector representation of text used for semantic similarity comparisons

**Q: Name the three main components of a RAG pipeline.**  
A: Embedding model, vector database, reranker (optional) + the LLM itself

**Q: When would you prefer RAG over fine-tuning?**  
A: When data changes frequently, sources need to be citable, or updating model weights is too expensive

### Data Exploration

**Q: What are the four statistical preprocessing steps in EDA?**  
A: Univariate analysis, missing value treatment, outlier treatment, collinearity treatment

**Q: What is VIF and what does a high value indicate?**  
A: Variance Inflation Factor; VIF > 5-10 indicates problematic multicollinearity

**Q: What is the key limitation of t-SNE vs. PCA?**  
A: t-SNE is non-deterministic, slow, can't project new samples, and doesn't preserve global structure well

**Q: What's the main advantage of UMAP over t-SNE?**  
A: Faster, preserves global structure, supports out-of-sample projection

### Cross-Validation

**Q: What is the key parameter to add for stratified train/test split in sklearn?**  
A: `stratify=y` in `train_test_split()`

**Q: What class does sklearn use for stratified k-fold?**  
A: `StratifiedKFold`

**Q: Why use stratified cross-validation?**  
A: To preserve class proportions in each fold, especially critical with imbalanced datasets

### Trustworthy AI

**Q: Name NVIDIA's 5 guiding principles for Trustworthy AI.**  
A: Safety & Security, Fairness, Transparency, Privacy, Accountability

**Q: What is NVIDIA Halos?**  
A: Full-stack AI safety system for physical AI (autonomous vehicles, robotics)

---

## 10. Practice Questions

### Conceptual

1. Explain the KV cache. Why does it grow with batch size and sequence length? What problems does this cause?

2. A company wants to deploy an LLM for real-time customer support. They need responses within 200ms and must answer questions about their proprietary product catalog (updated daily). Would you recommend RAG or fine-tuning? Justify your answer.

3. You have a dataset where 5% of samples are class 1 (fraud) and 95% are class 0 (normal). Why is standard k-fold cross-validation risky here? What should you use instead?

4. Your EDA reveals that two features (feature_A and feature_B) have a correlation of 0.97. What problem does this cause in a linear model? How would you detect this formally? What options do you have to fix it?

5. Explain the difference between pipeline parallelism and tensor parallelism. What inefficiency does pipeline parallelism suffer from, and how is it mitigated?

### Technical / Applied

1. You want to run Llama-2 70B (FP16) on a server with 4× A100 80GB GPUs. How much memory do model weights alone require? Would they fit on a single GPU? What parallelism strategy would you use?
   > *Hint: 70B params × 2 bytes/param (FP16) = 140 GB*

2. Write the sklearn code to perform 5-fold stratified cross-validation and print the accuracy for each fold.

3. You are building a RAG pipeline for a legal firm. The firm has 500,000 documents. What are the key design decisions you need to make? (Think: chunking, embedding model, vector DB, reranking, LLM prompt design)

4. During EDA you notice that the `income` feature has values: [30K, 35K, 40K, 45K, 8000K]. What type of issue is this? What are your options for handling it?

5. A model deployed in production begins showing degraded performance 3 months after launch. From a Trustworthy AI perspective, what processes should have been in place, and what would you do now?

### Formula Review

| Formula | Meaning |
|---------|---------|
| `KV size/token = 2 × L × H × P` | L=layers, H=hidden_size, P=precision_bytes |
| `Total KV = B × S × 2 × L × H × P` | B=batch_size, S=seq_length |
| `Model memory (FP16) = params × 2 bytes` | Quick sizing estimate |
| `VIF_i = 1/(1-R²_i)` | R² from regressing feature i on all others |

---

*End of Study Materials — Good luck!*
