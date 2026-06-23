# NVIDIA-Certified Associate: Generative AI LLM (NCA-GENL)

## Exam-Aligned Study Guide

> Exam: 50–60 questions | 60 minutes | $125 | Online proctored | Valid 2 years  
> Study guide aligned to official PDF blueprint (Jan 2025)

---

## Exam Blueprint at a Glance

| Domain | Weight | ~Questions |
|--------|--------|-----------|
| [1. Core ML & AI Knowledge](#domain-1-core-ml--ai-knowledge--30) | **30%** | ~15–18 |
| [2. Data Analysis](#domain-2-data-analysis--14) | **14%** | ~7–8 |
| [3. Experimentation](#domain-3-experimentation--22) | **22%** | ~11–13 |
| [4. Software Development](#domain-4-software-development--24) | **24%** | ~12–14 |
| [5. Trustworthy AI](#domain-5-trustworthy-ai--10) | **10%** | ~5–6 |

---

## Domain 1: Core ML & AI Knowledge — 30%

> Knowledge of algorithms, conventions, and techniques that allow computers to learn from and make predictions based on data.

### 1.1 — Model Scalability, Performance & Reliability

**Key concepts:** model deployment, GPU memory, throughput vs. latency tradeoffs.

- **Throughput:** tokens generated per second across many users (optimize with batching)
- **Latency:** time to first token / time to complete (optimize with smaller models, speculative decoding)
- **Scalability:** ability to handle more concurrent requests without degradation
- **Reliability:** model behaves consistently; outputs don't drift; no silent failures

### 1.2 & 1.3 — LLM Use Cases: RAG, Chatbots, Summarizers

#### What is an LLM?

Large Language Models (LLMs) are deep learning algorithms trained on internet-scale datasets with hundreds of billions of parameters. They generate text **autoregressively** — one token at a time, each token depending on all prior tokens.

**Common enterprise use cases:**

- **RAG** — Retrieve external knowledge to ground responses (see §1.4)
- **Chatbots** — Conversational agents with memory of conversation history
- **Summarizers** — Condense long documents to key points
- **Code generation** — GitHub Copilot-style assistants
- **Named Entity Recognition (NER)** — Extract people, places, organizations from text
- **Question-Answering** — Answer questions from a document or knowledge base
- **Zero-shot classification** — Classify text into categories with no training examples

### 1.4 — RAG: Retrieval-Augmented Generation

RAG enhances an LLM with external, current, domain-specific data via a **vector database**.

#### RAG Pipeline

```
User Query
    │
    ▼
[Embedding Model] → Query Vector (float array)
    │
    ▼
[Vector Database] → ANN Search → Top-K Chunks
    │
    ▼
[Optional: Reranker] → Ranked Chunks
    │
    ▼
[LLM] ← (System Prompt + Retrieved Chunks + User Query)
    │
    ▼
Answer (with source citations)
```

#### Why RAG?

| Problem with base LLMs | RAG Solution |
|------------------------|-------------|
| Knowledge frozen at training cutoff | Retrieve live/updated docs |
| Hallucination (plausible but wrong) | Ground in real source documents |
| No citations | Return source provenance |
| Can't access private data | Embed proprietary docs into vector DB |

#### RAG vs. Fine-Tuning

| | RAG | Fine-Tuning |
|--|-----|-------------|
| **Use when** | Data changes often; need citations | Change model behavior/style/domain |
| **Cost** | Low (no retraining) | High (GPU compute) |
| **Update speed** | Real-time | Requires retraining cycle |
| **Hallucination risk** | Lower (source-grounded) | Higher |

**NVIDIA RAG tools:** NeMo Retriever, RAPIDS RAFT (GPU-accelerated vector search)

### 1.5 — ML Fundamentals

#### Feature Engineering

- **Numerical:** normalization, standardization, binning
- **Categorical:** one-hot encoding, label encoding, embeddings
- **Text:** TF-IDF, bag-of-words, word embeddings (Word2Vec, GloVe)
- **Feature selection:** remove low-variance features, use VIF for collinearity

#### Cross-Validation

Evaluate model generalization by testing on held-out data:

- **k-Fold:** Split data into k equal folds; rotate test fold
- **Stratified k-Fold:** Preserves class proportions per fold (critical for imbalanced data)

```python
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5)
for train_idx, test_idx in skf.split(X, y):
    X_train, X_test = X[train_idx], X[test_idx]
```

#### Model Comparison

- Compare on the **same validation set / same CV splits**
- Use statistical tests (t-test, Wilcoxon) for significance
- Report mean ± std across folds, not just best fold

#### Key ML Algorithm Types

| Type | Examples |
|------|---------|
| **Supervised** | Linear/logistic regression, SVM, decision trees, XGBoost, neural networks |
| **Unsupervised** | K-means, DBSCAN, PCA, autoencoders |
| **Self-supervised** | LLM pretraining (predict next token), BERT (masked language model) |
| **Reinforcement** | PPO (used in RLHF), Q-learning |

### 1.6 — Python NLP Packages

#### spaCy

Industrial-strength NLP library.

```python
import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")

# Tokenization
tokens = [token.text for token in doc]

# POS tagging
pos_tags = [(token.text, token.pos_) for token in doc]

# Named Entity Recognition
entities = [(ent.text, ent.label_) for ent in doc.ents]
# → [("Apple", "ORG"), ("U.K.", "GPE"), ("$1 billion", "MONEY")]

# Lemmatization
lemmas = [(token.text, token.lemma_) for token in doc]
```

**spaCy pipeline components:** tokenizer → tagger → parser → NER → lemmatizer

#### NumPy

Numerical arrays; foundation of ML in Python.

```python
import numpy as np
arr = np.array([1, 2, 3])
arr.dot(arr)          # dot product
np.linalg.norm(arr)   # vector magnitude (for cosine similarity)
```

#### Vector Databases

Store and search high-dimensional embeddings:

- **Chroma** — open source, local
- **Pinecone** — managed cloud service
- **FAISS** — Meta's fast ANN library
- **pgvector** — PostgreSQL extension
- **NVIDIA RAPIDS RAFT** — GPU-accelerated

#### Key similarity measure: Cosine Similarity

```
cosine_sim(A, B) = (A · B) / (||A|| × ||B||)
```

Range: -1 to 1; higher = more similar. Used in vector DB search.

### 1.7 — Reading Research Papers

Key papers to know:

- **"Attention Is All You Need"** (Vaswani et al., 2017) — Introduced the Transformer
- **BERT** (Devlin et al., 2018) — Bidirectional encoder; MLM + NSP pretraining
- **GPT series** — Decoder-only autoregressive models
- **LoRA** (Hu et al., 2021) — Low-rank adaptation for efficient fine-tuning

### 1.8 — Text Embeddings

An **embedding** is a dense numeric vector representing the semantic meaning of text.

#### How embeddings are created

1. Pass text through an encoder model (e.g., sentence-transformers, BERT)
2. Pool token embeddings (CLS token or mean pooling)
3. Result: fixed-length float vector (e.g., 768 or 1536 dimensions)

#### Embedding models

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(["Hello world", "Bonjour le monde"])
# Returns: numpy array shape (2, 384)
```

#### NVIDIA embedding: `nvidia/nv-embedqa-e5-v5` — optimized for enterprise RAG

### 1.9 — Prompt Engineering

The practice of crafting inputs to guide LLM outputs.

#### Prompting Strategies

| Strategy | Description | Example |
|----------|-------------|---------|
| **Zero-shot** | No examples provided | "Classify sentiment: 'Great product!'" |
| **Few-shot** | 2–5 examples in prompt | "Positive: 'Great!' Negative: 'Awful' → 'Okay':" |
| **Chain-of-Thought (CoT)** | Ask model to reason step by step | "Think step by step..." |
| **System prompt** | Set persona/behavior | "You are a helpful medical assistant..." |
| **Role prompting** | Assign expert role | "As a Python expert, review this code..." |

#### Chat Message Roles (OpenAI-style, used by most LLMs)

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "What is RAG?"},
    {"role": "assistant", "content": "RAG stands for..."},  # few-shot example
    {"role": "user",   "content": "How do I implement it?"}
]
```

#### Iterative Prompt Engineering

1. Start with a simple prompt
2. Evaluate output against desired criteria
3. Add constraints, examples, or format instructions
4. Repeat until output quality is acceptable

#### LangChain for prompt management

```python
from langchain.prompts import ChatPromptTemplate
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {domain}."),
    ("user", "{question}")
])
chain = prompt | llm
chain.invoke({"domain": "medicine", "question": "What is RAG?"})
```

### 1.10 — Transformer Architecture

The core architecture of all modern LLMs (from "Attention Is All You Need", 2017).

#### Components

```
Input → [Tokenizer] → Token IDs
     → [Embedding Layer] → Token Embeddings
     → [+ Positional Encoding] → Positioned Embeddings
     → [Encoder or Decoder Blocks × N]
         Each block:
           [Multi-Head Self-Attention]
           [Add & Norm (residual)]
           [Feed-Forward Network]
           [Add & Norm (residual)]
     → [Linear + Softmax] → Next Token Probabilities
```

#### Scaled Dot-Product Attention

```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

- **Q** (Query): what we're looking for
- **K** (Key): what each token offers
- **V** (Value): what gets returned
- **√d_k**: scaling factor to prevent vanishing gradients

#### Multi-Head Attention (MHA)

Run attention multiple times in parallel with different learned projections:

```
MultiHead(Q,K,V) = Concat(head_1, ..., head_h) × W_O
where head_i = Attention(Q×W_Q_i, K×W_K_i, V×W_V_i)
```

Benefits: model attends to information from different representational subspaces simultaneously.

#### Encoder vs. Decoder Architectures

| Architecture | Models | Used for |
|-------------|--------|---------|
| **Encoder-only** | BERT, RoBERTa | Classification, NER, embeddings |
| **Decoder-only** | GPT, LLaMA, Nemotron | Text generation, chatbots |
| **Encoder-Decoder** | T5, BART | Translation, summarization |

#### BERT vs. GPT

| | BERT | GPT |
|--|------|-----|
| **Attention** | Bidirectional (sees full context) | Causal/unidirectional (left-to-right only) |
| **Pretraining** | Masked Language Model (MLM) | Next token prediction |
| **Good for** | Understanding tasks (NER, classification) | Generation tasks |

#### Activation Functions

| Function | Formula | Used in |
|----------|---------|---------|
| **ReLU** | max(0, x) | Early neural networks |
| **GELU** | x · Φ(x) | BERT, GPT-2 |
| **SiLU/Swish** | x · σ(x) | LLaMA, modern LLMs |

#### Foundation Models

Large models pretrained on massive datasets that can be adapted to many downstream tasks via:

1. **Zero-shot prompting** — Use as-is
2. **Few-shot prompting** — In-context examples
3. **Fine-tuning** — Update all weights on task-specific data
4. **PEFT/LoRA** — Update only a small subset of weights

### LoRA: Low-Rank Adaptation

Efficient fine-tuning: instead of updating all weights W, add a low-rank decomposition:

```
W_new = W_frozen + BA
where B ∈ R^(d×r), A ∈ R^(r×k), rank r << min(d,k)
```

- **Trainable parameters:** only A and B matrices (~0.1–1% of total)
- **Original weights:** frozen (no gradient updates)
- **r (rank):** hyperparameter controlling capacity (typical: 4–64)

**PEFT (Parameter-Efficient Fine-Tuning):** umbrella term including LoRA, prefix tuning, adapters, prompt tuning.

```python
from peft import LoraConfig, get_peft_model
lora_config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj","v_proj"])
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()  # e.g., "0.5% of parameters are trainable"
```

### Transfer Learning

Take a model pretrained on large data, adapt it to a specific task:

1. **Feature extraction:** freeze all layers; only train new head
2. **Fine-tuning:** unfreeze some or all layers; train with small learning rate
3. **PEFT:** fine-tune with minimal parameter changes (see LoRA above)

---

## Domain 2: Data Analysis — 14%

> Inspecting, cleansing, transforming, and modeling data with the goal of discovering useful information.

### 2.1–2.2 — Metrics and Performance Evaluation

#### Classification Metrics

| Metric | Formula | Notes |
|--------|---------|-------|
| **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Misleading on imbalanced data |
| **Precision** | TP/(TP+FP) | "Of predicted positives, how many are correct?" |
| **Recall/Sensitivity** | TP/(TP+FN) | "Of actual positives, how many did we find?" |
| **F1 Score** | 2×(P×R)/(P+R) | Harmonic mean; good for imbalanced classes |
| **AUC-ROC** | Area under ROC curve | 0.5=random, 1.0=perfect |

#### Regression Metrics

| Metric | Formula | Notes |
|--------|---------|-------|
| **MSE** | mean((y-ŷ)²) | Penalizes large errors heavily |
| **RMSE** | √MSE | Same units as target |
| **MAE** | mean(\|y-ŷ\|) | More robust to outliers |
| **R²** | 1 - SS_res/SS_tot | Proportion of variance explained; 1.0 = perfect |

#### LLM-Specific Metrics

| Metric | What it measures |
|--------|-----------------|
| **Perplexity** | How well model predicts test text; lower = better |
| **BLEU** | Machine translation quality; n-gram overlap with reference |
| **ROUGE** | Summarization quality; recall-oriented n-gram overlap |
| **BERTScore** | Semantic similarity using BERT embeddings |

#### Loss Functions

| Function | Use case | Formula |
|----------|---------|---------|
| **Cross-Entropy Loss** | Classification, LLM next-token | -Σ y·log(ŷ) |
| **Binary Cross-Entropy** | Binary classification | -(y·log(p) + (1-y)·log(1-p)) |
| **MSE Loss** | Regression | mean((y-ŷ)²) |
| **KL Divergence** | Compare distributions (VAEs, RLHF) | Σ P(x)·log(P(x)/Q(x)) |

### 2.3–2.5 — Data Analysis Workflow

#### Exploratory Data Analysis (EDA) Checklist

1. Shape, dtypes, basic stats (`df.describe()`, `df.info()`)
2. Missing values → decide: delete, impute, predict
3. Distribution of each feature (histograms, box plots)
4. Class balance for classification targets
5. Outlier detection (Z-score, IQR)
6. Correlation matrix / VIF for collinearity
7. Feature vs. target relationships

#### Missing Values

| Method | When to Use |
|--------|------------|
| **Deletion** | MCAR, small % missing |
| **Mean/Median imputation** | Numerical, not too skewed |
| **Mode imputation** | Categorical |
| **Model-based** | Complex relationships, MNAR |

#### Outlier Treatment

Detection: Z-score > 3 or IQR × 1.5 below Q1 / above Q3.
Options: delete (if error), transform (log/sqrt), cap (Winsorize), separate model.

#### Collinearity

- **Detect:** correlation matrix (>0.8 flag) or VIF (>5–10 flag)
- **Fix:** remove one of correlated pair, use PCA, apply Ridge/Lasso regularization

### NLP Data Preprocessing

#### Tokenization

Splitting text into units (words, subwords, characters):

```python
# sklearn
from sklearn.feature_extraction.text import CountVectorizer
vec = CountVectorizer()
X = vec.fit_transform(["hello world", "hello nlp"])
```

#### Stemming vs. Lemmatization

| | Stemming | Lemmatization |
|--|----------|--------------|
| **What it does** | Chop suffix by rule | Map to dictionary base form |
| **Example** | "running" → "run" (Porter: "runn") | "running" → "run" (correct) |
| **Quality** | Faster, less accurate | Slower, more accurate |
| **Tools** | NLTK Porter/Snowball | spaCy, NLTK WordNetLemmatizer |

```python
import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp("The cats are running quickly")
lemmas = [token.lemma_ for token in doc]  # ['the','cat','be','run','quickly']
```

#### TF-IDF (Term Frequency-Inverse Document Frequency)

Weight words by importance in a document relative to all documents:

```
TF-IDF(t,d) = TF(t,d) × log(N / df(t))
```

```python
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(corpus)
```

### Data Visualization

#### Dimensionality Reduction Comparison

| Method | Type | Speed | Global structure | Out-of-sample |
|--------|------|-------|-----------------|--------------|
| **PCA** | Linear | Fast | Good | Yes |
| **t-SNE** | Non-linear | Slow | Poor | No |
| **UMAP** | Non-linear | Medium | Good | Yes |

**PCA:** maximizes variance; each PC is orthogonal. Normalize first.  
**t-SNE:** minimizes KL(P‖Q); good for cluster visualization; non-deterministic.  
**UMAP:** topological approach; faster than t-SNE; preserves global structure better.

### RAPIDS / GPU-Accelerated Data Science

NVIDIA RAPIDS brings GPU acceleration to the Python data science stack:

| RAPIDS Library | CPU Equivalent | Function |
|----------------|---------------|---------|
| **cuDF** | pandas | DataFrame operations |
| **cuML** | scikit-learn | ML algorithms (KNN, PCA, XGBoost) |
| **cuGraph** | NetworkX | Graph analytics |
| **cuVS / RAFT** | FAISS | Vector search |

```python
import cudf
df = cudf.read_csv("large_file.csv")   # GPU DataFrame
result = df.groupby("category").mean() # GPU-accelerated groupby
```

---

## Domain 3: Experimentation — 22%

> Study of how to perform, evaluate, and interpret experiments, including AI model evaluation and RLHF.

### 3.1–3.2 — Experimental Design & Model Comparison

#### A/B Testing in ML

Compare two model versions (A = control, B = treatment) on real traffic or test sets:

```
1. Define metric (e.g., click-through rate, task completion)
2. Determine sample size (power analysis: α=0.05, β=0.80)
3. Randomly split users into group A and group B
4. Run experiment for sufficient duration
5. Apply statistical test (t-test, chi-squared)
6. Report p-value and effect size; decide if B is significantly better
```

**Key concepts:**

- **Statistical significance** (p < 0.05): result is unlikely due to chance
- **Practical significance**: effect is large enough to matter in production
- **Confidence interval**: range of plausible values for the true effect

#### Comparing LLMs

- Same test set; measure accuracy, F1, BLEU, ROUGE, or task-specific metrics
- Use **GLUE / SuperGLUE** benchmarks for standardized NLU evaluation

#### GLUE Benchmark

**General Language Understanding Evaluation (GLUE)** — 9 NLU tasks:

- CoLA (grammar), SST-2 (sentiment), MRPC (paraphrase), STS-B (similarity)
- QQP, MNLI, QNLI, RTE, WNLI

**SuperGLUE** — Harder follow-up: includes BoolQ, CB, COPA, MultiRC, ReCoRD, WiC, WSC.

Models report a **composite GLUE score** (average across tasks). Higher = better general NLU.

### 3.3–3.5 — RLHF and Alignment

#### RLHF (Reinforcement Learning from Human Feedback)

Three-step process to align LLMs with human preferences:

```
Step 1: Supervised Fine-Tuning (SFT)
  → Fine-tune base LLM on high-quality human demonstrations
  → Result: SFT model that follows instructions

Step 2: Train Reward Model (RM)
  → Generate multiple responses per prompt
  → Human raters rank responses (A > B > C)
  → Train a reward model to predict human preference score
  → The RM learns: "what makes a response good?"

Step 3: Fine-Tune with PPO (Reinforcement Learning)
  → Use PPO (Proximal Policy Optimization) to update LLM
  → Maximize reward model score
  → Add KL penalty (prevent LLM from drifting too far from SFT baseline)
  → Result: model that generates preferred responses
```

**Key terms:**

- **PPO (Proximal Policy Optimization):** RL algorithm; limits update size to avoid destabilization
- **KL divergence penalty:** Keeps the RL-tuned model close to the SFT model
- **Policy:** The LLM (maps prompt → token sequence)
- **Reward signal:** Score from the reward model

#### DPO (Direct Preference Optimization)

Newer alternative to RLHF — trains directly on preference pairs without a separate reward model. Simpler and more stable than PPO.

### Hallucination in LLMs

**Definition:** LLM generates factually incorrect but plausible-sounding text.

**Types:**

- **Intrinsic hallucination:** Contradicts provided source material
- **Extrinsic hallucination:** Cannot be verified from source (added "facts")

**Causes:**

- Training data contains errors/inconsistencies
- Model over-relies on parametric memory instead of context
- Exposure bias during training vs. generation

**Mitigation strategies:**

1. **RAG** — Ground responses in retrieved documents
2. **Self-consistency** — Sample multiple outputs; pick most consistent
3. **Constitutional AI / RLHF** — Train to be honest and calibrated
4. **Factuality prompting** — "Only answer based on provided context"
5. **Evaluation** — Check faithfulness and groundedness in RAG pipelines

### Evaluating RAG Pipelines

Three key dimensions (RAGAs framework):

| Metric | Meaning | What to check |
|--------|---------|--------------|
| **Faithfulness** | Does the answer stick to retrieved context? | LLM not hallucinating beyond context |
| **Answer Relevance** | Is the answer relevant to the question? | Retrieval quality |
| **Context Recall** | Did we retrieve all needed information? | Retrieval coverage |

```python
# RAGAs evaluation library
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall
result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_recall])
```

### Zero-Shot and Few-Shot Evaluation

**Zero-shot evaluation:** Test model on a task with no examples in context.  
**Few-shot evaluation:** Provide 1–5 examples in the prompt; test on remainder.  
**Cross-validation:** k-fold splitting to estimate generalization (see Domain 1.5).

### Inference Optimization (Experimentation Context)

When comparing deployment configurations:

- **Quantization:** FP32 → INT8 → FP8; measure accuracy delta
- **Batching:** Measure throughput (tokens/sec) vs. latency (ms to first token)
- **Speculative decoding:** Measure speedup; verify same output quality

---

## Domain 4: Software Development — 24%

> Create, maintain, and test software for LLM applications.

### 4.1–4.2 — Building LLM Applications

#### LangChain

Open-source framework for building LLM-powered applications.

**Core concepts:**

| Concept | Description |
|---------|-------------|
| **Model** | Any LLM or chat model (OpenAI, Anthropic, local) |
| **Prompt Template** | Parameterized prompt with variables |
| **Chain** | Sequence of components: prompt → model → output parser |
| **Agent** | LLM that decides which tools to call |
| **Tool** | Function the agent can invoke (search, calculator, DB) |
| **Memory** | Store conversation history for multi-turn chat |
| **Document Loader** | Ingest PDFs, web pages, databases into LangChain |
| **Vector Store** | Store embeddings for retrieval |
| **Retriever** | Interface to search vector store |

#### LangChain RAG Pipeline

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA

# 1. Load documents
loader = PyPDFLoader("document.pdf")
docs = loader.load()

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# 3. Embed and store
vectorstore = Chroma.from_documents(chunks, OpenAIEmbeddings())

# 4. Build QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model="gpt-4"),
    retriever=vectorstore.as_retriever(search_kwargs={"k": 4})
)

# 5. Query
result = qa_chain.invoke({"query": "What are the key findings?"})
```

#### LangGraph

Extension for building **stateful, multi-step agents** with cycles and branches:

- Define a graph of nodes (LLM calls, tool calls, decision logic)
- Supports loops (iterative refinement), human-in-the-loop, parallel branches

### 4.3 & 4.6 — Python ML Libraries

#### HuggingFace Transformers

```python
from transformers import pipeline

# Text classification
classifier = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english")
result = classifier("This movie was amazing!")
# → [{"label": "POSITIVE", "score": 0.9998}]

# Named Entity Recognition
ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english")
entities = ner("Apple is looking at buying U.K. startup")

# Question Answering
qa = pipeline("question-answering")
result = qa(question="What is RAG?", context="RAG stands for Retrieval-Augmented Generation...")

# Text Generation
generator = pipeline("text-generation", model="gpt2")
output = generator("The future of AI is", max_new_tokens=50)

# Zero-shot classification
classifier = pipeline("zero-shot-classification")
result = classifier("I love programming", candidate_labels=["technology", "sports", "food"])
```

#### HuggingFace AutoModel API

```python
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
import torch

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased")

# Tokenize input
inputs = tokenizer("Hello, world!", return_tensors="pt", padding=True, truncation=True)
outputs = model(**inputs)

# Get embeddings (CLS token)
embeddings = outputs.last_hidden_state[:, 0, :]  # shape: (batch, hidden_size)
```

#### HuggingFace Hub

```python
from huggingface_hub import hf_hub_download
# Download a specific model file
model_path = hf_hub_download(repo_id="meta-llama/Llama-2-7b-hf", filename="config.json")
```

**Key HuggingFace model types:**

- **Encoder models** (BERT family): classification, NER, embeddings, QA
- **Decoder models** (GPT family): text generation, chatbots
- **Encoder-Decoder** (T5, BART): translation, summarization

### 4.4 — System Requirements for LLMs

GPU memory estimation:

```
Model weights (FP16) ≈ num_parameters × 2 bytes
7B model  → ~14 GB
13B model → ~26 GB
70B model → ~140 GB (requires multi-GPU)
```

Additional memory for:

- **KV cache** = batch_size × seq_len × 2 × num_layers × hidden_size × precision_bytes
- **Activations** during forward pass
- **Optimizer states** during fine-tuning (Adam: 3× model size)

### 4.5 — Monitoring ML Systems

- **Data drift:** Input distribution shifts from training distribution
- **Concept drift:** Relationship between input and output changes
- **Model degradation:** Performance drops over time
- **Monitoring tools:** MLflow, Weights & Biases, Evidently AI

### 4.7 — Deployment: Triton Inference Server

NVIDIA Triton (now Dynamo-Triton) is a production-grade model serving system.

#### Key Features

- **Multi-framework:** TensorRT, PyTorch, ONNX, TensorFlow, Python, RAPIDS FIL
- **Dynamic batching:** Group requests to maximize GPU utilization
- **Concurrent model execution:** Run multiple models simultaneously
- **Ensemble models:** Chain preprocessing → model → postprocessing as a pipeline
- **gRPC / HTTP REST:** Standard inference protocols

#### Model Repository Structure

```
model_repository/
├── text_classifier/
│   ├── config.pbtxt        # model configuration
│   └── 1/
│       └── model.onnx      # model version 1
└── embedding_model/
    ├── config.pbtxt
    └── 1/
        └── model.plan      # TensorRT engine
```

#### config.pbtxt Example

```protobuf
name: "text_classifier"
backend: "onnxruntime"
max_batch_size: 32
input [{ name: "input_ids" data_type: TYPE_INT64 dims: [128] }]
output [{ name: "logits"   data_type: TYPE_FP32  dims: [2]   }]
dynamic_batching { preferred_batch_size: [8, 16] max_queue_delay_microseconds: 1000 }
```

### TensorRT and Optimization

**TensorRT** compiles neural networks into optimized engines for NVIDIA GPUs:

- Layer fusion, precision calibration (FP32/FP16/INT8/FP8)
- TensorRT-LLM extends this for LLMs: in-flight batching, speculative decoding

**ONNX (Open Neural Network Exchange):**

- Format-agnostic model representation (export from PyTorch/TF, import anywhere)
- Key for portability and TensorRT optimization

```python
import torch.onnx
torch.onnx.export(model, dummy_input, "model.onnx", 
                  input_names=["input"], output_names=["output"])
```

### Distributed Training: NCCL and AllReduce

**NCCL (NVIDIA Collective Communications Library):** Optimized multi-GPU communication.

**AllReduce:** Aggregate gradients across all GPUs during distributed training.

- Each GPU computes local gradients on its mini-batch
- AllReduce sums/averages gradients across all GPUs
- All GPUs update their model weights identically
- Result: identical model update as if one GPU saw the full batch

**Ring-AllReduce:** Each GPU sends to its "right neighbor" in a ring — scales efficiently with GPU count.

```
GPU0 → GPU1 → GPU2 → GPU3 → GPU0 (ring topology)
After reduce: all GPUs have same summed gradients
```

### BERT: Key Architecture Details

- **Pretraining task 1 — MLM:** Randomly mask 15% of tokens; predict masked tokens
- **Pretraining task 2 — NSP:** Predict if sentence B follows sentence A
- **Input:** [CLS] token + sentence + [SEP] + optional second sentence + [SEP]
- **CLS token:** Used as sentence-level representation for classification
- **Hidden size:** 768 (BERT-base), 1024 (BERT-large)
- **Fine-tuning:** Add a task head on [CLS] output; train end-to-end

---

## Domain 5: Trustworthy AI — 10%

> Creation and assessment of ethical, energy-conscious, and reliable AI systems.

### 5.1 — Ethical Principles of Trustworthy AI

NVIDIA's Five Principles:

| Principle | Definition |
|-----------|-----------|
| **Safety & Security** | Systems perform as intended; avoid unintended harm and malicious threats |
| **Fairness** | AI treats all people equitably; avoids perpetuating bias |
| **Transparency** | Explainable in non-technical language; cite sources |
| **Privacy** | Comply with privacy laws; respect personal data norms |
| **Accountability** | Clear ownership and responsibility for AI decisions |

> "Trustworthiness is a fundamental property of our technology." — Jensen Huang, NVIDIA CEO

### 5.2 — Data Privacy and Consent

**Key concepts:**

- **GDPR:** EU regulation requiring explicit consent, right to deletion, data minimization
- **PII (Personally Identifiable Information):** Names, emails, SSNs, IPs — must be protected
- **Data consent:** Users must agree to how their data is used for training
- **Data minimization:** Collect only what's needed for the stated purpose
- **Differential privacy:** Add calibrated noise to data/model to prevent re-identification

**Training data risks:**

- LLMs can memorize and regurgitate PII from training data
- Use data de-identification, anonymization, and synthetic data generation

### 5.3 — NVIDIA Tools for AI Trustworthiness

| Tool | Purpose |
|------|---------|
| **NVIDIA Halos** | Full-stack safety system for physical AI (autonomous vehicles, robotics) |
| **Model Cards++** | Expanded documentation templates (open source: `NVIDIA/Trustworthy-AI`) |
| **SteeLM** | Model alignment technique using human feedback at inference time |
| **NeMo Guardrails** | Add programmable guardrails to LLM responses (block harmful outputs) |
| **TAO Toolkit** | Data curation for unbiased computer vision datasets |

#### NeMo Guardrails

Adds safety rails to LLM applications:

```python
from nemoguardrails import LLMRails, RailsConfig
config = RailsConfig.from_path("./config")
rails = LLMRails(config)
response = await rails.generate_async(messages=[{"role": "user", "content": user_input}])
```

### 5.4 — Minimizing Bias in AI Systems

**Types of AI bias:**

| Type | Description | Example |
|------|-------------|---------|
| **Selection bias** | Training data not representative | Facial recognition trained mostly on light skin |
| **Measurement bias** | Proxy labels for protected attributes | Using zip code as proxy for race |
| **Aggregation bias** | Single model for heterogeneous groups | One model fits all but works poorly for subgroups |
| **Deployment bias** | Used in context different from training | Medical model deployed on different demographics |
| **Algorithmic bias** | Model amplifies biases in data | Recommender system creates filter bubbles |

**Mitigation strategies:**

1. **Diverse training data** — Audit and balance representation
2. **Fairness metrics** — Measure performance across demographic groups (demographic parity, equalized odds)
3. **Bias auditing tools** — IBM AI Fairness 360, Google What-If Tool
4. **Model cards** — Document known limitations, training data, evaluation results
5. **Human-in-the-loop** — Keep humans in high-stakes decisions
6. **Regular re-evaluation** — Monitor for drift in fairness metrics post-deployment

---

## Key Formulas Reference

| Formula | Meaning |
|---------|---------|
| `Attention(Q,K,V) = softmax(QK^T/√d_k)V` | Scaled dot-product attention |
| `KV cache size = B × S × 2 × L × H × P` | B=batch, S=seq_len, L=layers, H=hidden, P=precision bytes |
| `Model weights (FP16) ≈ params × 2 bytes` | GPU memory sizing |
| `F1 = 2×(P×R)/(P+R)` | Harmonic mean of precision and recall |
| `TF-IDF(t,d) = TF(t,d) × log(N/df(t))` | Term importance weighting |
| `cosine_sim(A,B) = A·B / (‖A‖×‖B‖)` | Embedding similarity |
| `VIF_i = 1/(1-R²_i)` | Variance Inflation Factor for collinearity |

---

## NVIDIA Tool Quick Reference

| Tool | Category | What It Does |
|------|----------|-------------|
| **TensorRT-LLM** | Inference | Optimized LLM inference; FP8; in-flight batching; 4.6× speedup on H100 |
| **Triton/Dynamo** | Serving | Multi-model, multi-framework serving; dynamic batching; gRPC+REST |
| **NeMo** | Training | End-to-end LLM training + fine-tuning framework |
| **NeMo Retriever** | RAG | Enterprise-grade semantic retrieval microservice |
| **NeMo Guardrails** | Safety | Programmable guardrails for LLM applications |
| **RAPIDS cuDF** | Data | GPU-accelerated pandas equivalent |
| **RAPIDS cuML** | ML | GPU-accelerated scikit-learn algorithms |
| **RAPIDS RAFT/cuVS** | Search | GPU-accelerated vector similarity search |
| **AI Workbench** | Dev | Unified environment for GenAI development and deployment |
| **Megatron-LM** | Training | Large-scale distributed training (tensor + pipeline parallelism) |

---

*Sources: NVIDIA NCA-GENL Exam Study Guide (Jan 2025), NVIDIA Developer Blog, HuggingFace Docs, LangChain Docs, Triton Docs, spaCy Docs, CMU ML Blog, Towards Data Science*
