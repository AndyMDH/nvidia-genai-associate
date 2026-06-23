# NCA-GENL Flashcards

## NVIDIA Certified Associate: Generative AI LLM

~80 cards weighted by exam domain. Study highest-weight domains first.

---

## Domain 1: Core ML & AI Knowledge (30%) — 24 cards

---

**Q1.** What does LLM stand for, and what are the two key characteristics that define one?

**A:** Large Language Model. Trained on internet-scale datasets with hundreds of billions of parameters. Generates text autoregressively (one token at a time, each depending on all prior tokens).

---

**Q2.** What is RAG and what core problem does it solve?

**A:** Retrieval-Augmented Generation. Solves the problem that LLMs have frozen knowledge (training cutoff) and can hallucinate. RAG retrieves current, real documents and grounds the LLM's response in them.

---

**Q3.** Walk through the RAG pipeline step by step.

**A:**

1. User submits query
2. Embedding model converts query → vector
3. Vector DB searches for nearest neighbors (ANN search)
4. Top-K chunks retrieved and converted to text
5. (Optional) Reranker reorders chunks by relevance
6. LLM receives: system prompt + retrieved chunks + user query
7. LLM generates answer, citing sources

---

**Q4.** When should you use RAG vs. fine-tuning?

**A:** RAG when: data changes frequently, need source citations, want real-time updates, lower cost. Fine-tuning when: need to change model behavior/style/domain vocabulary, data is stable, willing to pay training cost.

---

**Q5.** What is the Transformer architecture? Name the key components.

**A:** Neural network architecture introduced in "Attention Is All You Need" (2017). Key components: tokenizer → embedding layer → positional encoding → N × (multi-head self-attention + feed-forward network + residual + LayerNorm) → linear + softmax output.

---

**Q6.** Write the scaled dot-product attention formula and explain Q, K, V.

**A:** `Attention(Q,K,V) = softmax(QK^T / √d_k) × V`

- **Q** (Query): what we're looking for
- **K** (Key): what each token "offers"
- **V** (Value): content that gets returned
- **√d_k**: scaling to prevent softmax from saturating

---

**Q7.** What is multi-head attention? Why use it?

**A:** Run attention multiple times in parallel with different learned weight matrices, then concatenate outputs. Allows the model to attend to information from different representational subspaces simultaneously — richer understanding of context.

---

**Q8.** Compare encoder-only, decoder-only, and encoder-decoder architectures. Give a model example for each.

**A:**

- **Encoder-only** (BERT, RoBERTa): bidirectional attention; good for understanding tasks (NER, classification, embeddings)
- **Decoder-only** (GPT, LLaMA, Nemotron): causal attention (left-to-right only); good for generation (chatbots, code)
- **Encoder-Decoder** (T5, BART): best for seq2seq (translation, summarization)

---

**Q9.** What is BERT? How was it pretrained?

**A:** Bidirectional Encoder Representations from Transformers. Pretrained with two tasks: (1) Masked Language Model (MLM): randomly mask 15% of tokens, predict them; (2) Next Sentence Prediction (NSP): predict if sentence B follows A. Uses [CLS] token for classification, bidirectional attention.

---

**Q10.** What is LoRA? How does it differ from full fine-tuning?

**A:** Low-Rank Adaptation. Instead of updating all weights W, adds two small trainable matrices: `W_new = W_frozen + B×A` where rank r << min(d,k). Only B and A are trained (~0.1–1% of parameters). Full fine-tuning updates every weight. LoRA is much cheaper, works almost as well.

---

**Q11.** What is PEFT?

**A:** Parameter-Efficient Fine-Tuning — umbrella term for methods that update only a small fraction of model parameters. Includes LoRA, prefix tuning, adapters, prompt tuning. Goal: adapt a large model to a specific task cheaply.

---

**Q12.** What are the three prompting strategies every practitioner should know?

**A:**

- **Zero-shot**: Give no examples; rely on model's pretrained knowledge
- **Few-shot**: Provide 2–5 examples in the prompt to guide output format/style
- **Chain-of-Thought (CoT)**: Ask model to reason step-by-step before answering ("Think step by step")

---

**Q13.** What are the three chat message roles in LLM APIs?

**A:**

- **system**: Sets model behavior, persona, constraints
- **user**: Human turn
- **assistant**: LLM's response (used for few-shot examples in multi-turn context)

---

**Q14.** What is an embedding, and how do you create one?

**A:** A dense numeric vector representing semantic meaning of text. Created by passing text through an encoder model (e.g., sentence-transformers) and pooling token representations. Result: fixed-length float array (e.g., 768 dims). Similar texts → vectors that are close in cosine similarity.

---

**Q15.** What is cosine similarity? Why use it for embeddings?

**A:** `cosine_sim(A,B) = A·B / (‖A‖ × ‖B‖)`. Measures angle between vectors, not magnitude. Range: -1 to 1. Preferred for embeddings because embedding magnitude doesn't indicate semantic relevance — direction does.

---

**Q16.** Name four vector databases and one key differentiator for each.

**A:** Chroma (open-source, local), Pinecone (managed cloud), FAISS (Meta, CPU/GPU, ultra-fast ANN), pgvector (PostgreSQL extension — SQL + vectors). NVIDIA RAPIDS RAFT/cuVS offers GPU-accelerated vector search.

---

**Q17.** What is transfer learning in the context of LLMs?

**A:** Using a model pretrained on massive data and adapting it for a specific task. Methods: (1) feature extraction — freeze backbone, train only head; (2) fine-tuning — unfreeze some/all layers; (3) PEFT/LoRA — train tiny subset of parameters. Enables high performance with much less task-specific data.

---

**Q18.** What is stratified k-fold cross-validation and when do you need it?

**A:** k-fold CV that preserves the class proportion in each fold. Use when: classification problem, especially with imbalanced classes. Without stratification, some folds may have very few (or zero) examples of the minority class. `sklearn.model_selection.StratifiedKFold`.

---

**Q19.** Name three spaCy operations and their outputs.

**A:**

- **Tokenization**: split text into tokens (`doc = nlp(text)`, `[t.text for t in doc]`)
- **NER**: extract named entities (`[(e.text, e.label_) for e in doc.ents]`)
- **Lemmatization**: map words to base form (`[t.lemma_ for t in doc]`)
- **POS tagging**: part-of-speech tags (`[t.pos_ for t in doc]`)

---

**Q20.** What is a foundation model?

**A:** A large model pretrained on massive, diverse data that serves as a base for many downstream tasks. Can be used zero-shot, few-shot, or fine-tuned. Examples: GPT-4, LLaMA, BERT, Nemotron. Distinct from task-specific models trained from scratch.

---

**Q21.** What activation function do modern LLMs (LLaMA, Nemotron) typically use?

**A:** **SiLU/Swish** (`x × σ(x)`). GPT-2/BERT use GELU. ReLU (`max(0,x)`) is used in older networks. The choice affects gradient flow and model expressiveness.

---

**Q22.** What is the difference between a language model's "parametric knowledge" and "contextual knowledge"?

**A:** **Parametric knowledge**: facts baked into model weights during training (frozen at training cutoff). **Contextual knowledge**: information provided in the prompt/context window at inference time (RAG retrieved docs, conversation history). RAG provides current contextual knowledge to supplement outdated parametric knowledge.

---

**Q23.** What is an autoregressive model?

**A:** A model that generates each output token conditioned on all previously generated tokens. LLMs like GPT are autoregressive: P(x_1,...,x_n) = ∏ P(x_t | x_1,...,x_{t-1}). This sequential dependency makes generation inherently sequential (one token at a time).

---

**Q24.** What is the purpose of positional encoding in a Transformer?

**A:** Attention is permutation-invariant — it doesn't know the order of tokens. Positional encoding injects position information by adding a position-dependent signal to each token embedding. Without it, "dog bites man" and "man bites dog" would look identical to the model.

---

## Domain 4: Software Development (24%) — 19 cards

---

**Q25.** What is LangChain and what problem does it solve?

**A:** Open-source Python framework for building LLM-powered applications. Solves the problem of orchestrating: prompt templates, LLM calls, output parsing, memory, tool use, and document retrieval into coherent pipelines (chains and agents).

---

**Q26.** Name the six core LangChain components.

**A:** Model (LLM/chat), PromptTemplate, Chain (sequence of components), Agent (LLM + tools), Memory (conversation history), Retriever (vector store interface). Document Loaders and Text Splitters handle ingestion.

---

**Q27.** What is the difference between LangChain, LangGraph, and LangSmith?

**A:**

- **LangChain**: high-level framework for building LLM chains and agents
- **LangGraph**: low-level orchestration for stateful, cyclic (loop-capable) agent workflows
- **LangSmith**: observability — tracing, debugging, and evaluation of LangChain apps

---

**Q28.** Write the HuggingFace `pipeline()` call for text classification.

**A:**

```python
from transformers import pipeline
classifier = pipeline("text-classification",
                      model="distilbert-base-uncased-finetuned-sst-2-english")
result = classifier("This product is amazing!")
# → [{"label": "POSITIVE", "score": 0.9998}]
```

---

**Q29.** Name six HuggingFace `pipeline()` tasks.

**A:** `text-classification`, `ner` (token-classification), `question-answering`, `text-generation`, `zero-shot-classification`, `summarization`, `translation`, `automatic-speech-recognition`, `fill-mask`.

---

**Q30.** What is AutoModel in HuggingFace? Give an example.

**A:** Auto classes automatically load the right model architecture for a given checkpoint. `AutoModel` loads the base model, `AutoModelForCausalLM` for generation, `AutoModelForSequenceClassification` for classification.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
```

---

**Q31.** What is NVIDIA Triton Inference Server? List four key features.

**A:** Production model serving system (now Dynamo-Triton). Features: (1) multi-framework support (TensorRT, ONNX, PyTorch, TF), (2) dynamic batching, (3) concurrent model execution, (4) ensemble models (chain preprocessing+model+postprocessing), (5) gRPC + HTTP/REST, (6) model management API.

---

**Q32.** Describe Triton's model repository structure.

**A:**

```
model_repository/
└── my_model/
    ├── config.pbtxt     # model configuration (backend, I/O shapes, batching)
    └── 1/               # version number
        └── model.onnx   # or model.pt, model.plan (TensorRT), etc.
```

Multiple versions can coexist; Triton manages which version to serve.

---

**Q33.** What is ONNX? Why is it important for LLM deployment?

**A:** Open Neural Network Exchange — an open format for representing ML models. Allows exporting from one framework (e.g., PyTorch) and importing into another (e.g., TensorRT, ONNX Runtime). Key for portability: train in PyTorch → optimize with TensorRT → serve with Triton.

---

**Q34.** What is TensorRT and what does TensorRT-LLM add?

**A:** **TensorRT**: NVIDIA compiler that optimizes neural networks for GPU inference (layer fusion, precision calibration, kernel auto-tuning). **TensorRT-LLM**: extends TensorRT specifically for LLMs with: in-flight batching, speculative decoding, FP8 kernels, multi-GPU support. Claims 4.6× speedup on H100 vs. A100.

---

**Q35.** Explain NCCL AllReduce in distributed training.

**A:** NCCL (NVIDIA Collective Communications Library) provides GPU-to-GPU communication primitives. AllReduce: each GPU computes gradients on its local mini-batch; AllReduce sums/averages gradients across all GPUs; all GPUs update their weights identically. Ring-AllReduce topology is efficient: each GPU passes data to its ring neighbor, requires 2(N-1) steps for N GPUs.

---

**Q36.** What is the difference between tensor parallelism and pipeline parallelism?

**A:**

- **Tensor parallelism:** Split individual weight matrices across GPUs (e.g., matrix columns). High inter-GPU communication within each layer.
- **Pipeline parallelism:** Split model layers into sequential stages across GPUs. Lower communication, but "pipeline bubbles" (idle GPUs) are a challenge. Microbatching reduces bubble size.

---

**Q37.** How much GPU memory does a 13B parameter model require at FP16?

**A:** 13B × 2 bytes/param = **26 GB**. Add KV cache (~several GB per request), activations, and optimizer states during fine-tuning (Adam adds ~3× model size). A100 80GB could serve the 13B model but tight for training.

---

**Q38.** What is quantization? What are the precision levels from largest to smallest?

**A:** Reducing numerical precision of model weights/activations. Levels: FP32 (32-bit, baseline) → FP16/BF16 (16-bit, 0.5× memory) → INT8 (8-bit, 0.25× memory) → FP8 (8-bit float, NVIDIA H100 native) → INT4 (4-bit, 0.125× memory). Trade-off: lower precision → less memory + faster → potential accuracy loss.

---

**Q39.** What is in-flight (continuous) batching?

**A:** An LLM serving optimization where finished sequences are immediately evicted from the batch and new requests join mid-execution, rather than waiting for all requests to finish. Dramatically increases GPU utilization when request lengths vary widely. Available in TensorRT-LLM.

---

**Q40.** What is speculative decoding?

**A:** A draft model (small, fast) predicts multiple future tokens. The main model verifies all draft tokens in a single parallel forward pass. Correct tokens are accepted (free speedup); first incorrect token and all after it are rejected. Effective when draft model is good (fast + accurate for easy completions).

---

**Q41.** What are NeMo Guardrails?

**A:** NVIDIA's open-source framework for adding programmable guardrails to LLM applications. Define rules to: block harmful/off-topic requests, enforce response format, prevent PII leakage, add content filters. Configured via YAML/Colang without modifying the model itself.

---

**Q42.** What is PagedAttention (vLLM)?

**A:** Inspired by OS virtual memory paging. KV cache is stored in non-contiguous blocks (pages) allocated on demand, eliminating memory fragmentation from over-provisioning. Enables larger effective batch sizes. Foundation of vLLM's memory efficiency.

---

**Q43.** Name three BERT input special tokens and their purpose.

**A:**

- **[CLS]**: First token; its hidden state used as sentence-level representation for classification
- **[SEP]**: Separates two sentences in NSP task; marks end of sequence
- **[MASK]**: Replaces randomly masked tokens during MLM pretraining

---

## Domain 3: Experimentation (22%) — 18 cards

---

**Q44.** What is A/B testing in ML? What are the key steps?

**A:** Compare two model versions (A=control, B=treatment). Steps: (1) define metric, (2) power analysis for sample size, (3) randomly split users, (4) run experiment for sufficient duration, (5) apply statistical test (t-test, chi-squared), (6) check p-value < 0.05 AND practical significance before deploying B.

---

**Q45.** What is p-value? What does p < 0.05 mean?

**A:** Probability of observing the measured effect (or more extreme) if the null hypothesis were true. p < 0.05 means there's < 5% chance the observed difference is due to random chance — conventionally called "statistically significant." Does NOT mean the effect is practically important.

---

**Q46.** What is RLHF? Walk through the three steps.

**A:** Reinforcement Learning from Human Feedback. Steps:

1. **SFT (Supervised Fine-Tuning):** Fine-tune base LLM on human-written demonstrations
2. **Reward Model:** Generate multiple responses per prompt; humans rank them; train model to predict human preference score
3. **PPO fine-tuning:** Use PPO to optimize LLM to maximize reward model score; add KL penalty to stay close to SFT baseline

---

**Q47.** What is PPO and why is it used in RLHF?

**A:** Proximal Policy Optimization — a trust-region RL algorithm that limits the size of policy updates to prevent destabilization. Used in RLHF because: LLMs are huge (updating too aggressively causes catastrophic forgetting); PPO has proven practical at scale for continuous/discrete action spaces.

---

**Q48.** What is the KL divergence penalty in RLHF and why is it needed?

**A:** KL(π_RL || π_SFT) — measures divergence between the RL-tuned policy and the original SFT model. Added to the PPO objective as a penalty to prevent the LLM from generating bizarre but high-reward outputs that game the reward model (reward hacking). Keeps the model's outputs linguistically reasonable.

---

**Q49.** What is hallucination in LLMs? Name two types.

**A:** Model generates factually incorrect but plausible-sounding text. Types: (1) **Intrinsic** — contradicts provided source material; (2) **Extrinsic** — adds unverifiable facts not in source. Mitigations: RAG, self-consistency, factuality prompting, constitutional AI, evaluation pipelines.

---

**Q50.** Name three metrics for evaluating RAG pipelines.

**A:**

1. **Faithfulness** — Does the answer stay true to retrieved context? (LLM not hallucinating)
2. **Answer Relevance** — Is the answer relevant to the question?
3. **Context Recall** — Did retrieval capture all information needed to answer?
Framework: RAGAs (`pip install ragas`)

---

**Q51.** What is GLUE? Name three tasks in it.

**A:** General Language Understanding Evaluation — standardized benchmark for NLU with 9 tasks. Tasks: SST-2 (sentiment), MNLI (natural language inference), CoLA (grammatical acceptability), QNLI (question-answer NLI), STS-B (semantic similarity), MRPC (paraphrase), RTE, WNLI, QQP.

---

**Q52.** What is SuperGLUE and how does it differ from GLUE?

**A:** Harder follow-up to GLUE, introduced after top models reached human performance on GLUE. Includes: BoolQ (yes/no QA), CB (commitment bank), COPA (causal reasoning), MultiRC (multi-sentence RC), ReCoRD, WiC (word-in-context), WSC (Winograd). Requires stronger reasoning.

---

**Q53.** What is perplexity as an LLM metric?

**A:** Measures how well the model predicts a test set. `PPL = exp(-1/N × Σ log P(x_i))`. Lower perplexity = model is more confident and correct on held-out text. Used to compare language models. Not sufficient alone for evaluating generation quality.

---

**Q54.** What is the difference between BLEU and ROUGE?

**A:**

- **BLEU** (Bilingual Evaluation Understudy): precision-oriented; measures n-gram overlap between generated and reference text. Used for machine translation.
- **ROUGE** (Recall-Oriented Understudy for Gisting Evaluation): recall-oriented; measures n-gram recall. Used for summarization. ROUGE-1 (unigrams), ROUGE-2 (bigrams), ROUGE-L (longest common subsequence).

---

**Q55.** What is zero-shot testing/evaluation?

**A:** Evaluating a model on a task it was never explicitly trained on. The model must generalize from its pretraining to handle new task types using only the natural language description of the task. Tests true generalization vs. memorization.

---

**Q56.** What is BERTScore?

**A:** Evaluates text similarity using contextual BERT embeddings instead of n-gram overlap. Captures semantic similarity (synonyms, paraphrases) that BLEU/ROUGE miss. Correlates better with human judgments for generation quality. Computes precision, recall, F1 using cosine similarity of token embeddings.

---

**Q57.** Name three methods to mitigate hallucination in LLM applications.

**A:**

1. **RAG** — Retrieve and inject relevant documents; instruct model to only use them
2. **Self-consistency** — Sample multiple responses; select the most consistent answer
3. **Factuality prompting** — "Answer only based on the provided context. If the answer isn't in the context, say 'I don't know.'"

---

**Q58.** What is cross-validation? What's the bias-variance tradeoff in choosing k?

**A:** Split dataset into k folds; train on k-1, test on 1, rotate. k=5 or 10 is standard. Low k → higher bias (less training data per fold), lower variance (more stable estimate). High k (up to N = LOOCV) → lower bias, higher variance, high compute. k=5 or 10 is the empirical sweet spot.

---

**Q59.** What is DPO? How does it compare to RLHF?

**A:** Direct Preference Optimization. Trains LLM directly on preference pairs (preferred vs. rejected response) without a separate reward model or RL loop. Mathematically equivalent to RLHF under certain assumptions but much simpler to implement — no PPO, no reward model training. More stable, less hyperparameter tuning needed.

---

**Q60.** What is inference optimization? Name four techniques.

**A:** Making LLM inference faster/cheaper. Techniques:

1. **Quantization** — lower precision (FP16, INT8, FP8)
2. **In-flight batching** — continuous batching for variable-length outputs
3. **Speculative decoding** — draft model + parallel verification
4. **KV cache management** — PagedAttention to reduce fragmentation
5. **Model parallelism** — spread model across multiple GPUs

---

**Q61.** What are the prefill and decode phases of LLM inference?

**A:**

- **Prefill**: Process all input tokens simultaneously → compute KV cache. Compute-bound.
- **Decode**: Generate tokens one at a time using KV cache. Memory-bandwidth-bound (must load entire model weights per step).
Decode phase is typically the bottleneck for long generations.

---

## Domain 2: Data Analysis (14%) — 11 cards

---

**Q62.** What is the difference between stemming and lemmatization?

**A:**

- **Stemming**: Chop word suffix by simple rule (Porter stemmer). Fast but crude. "running" → "run" OR "runn". No guarantee of real word.
- **Lemmatization**: Map to actual dictionary base form using morphological analysis. "running" → "run"; "was" → "be". Slower but linguistically correct.

---

**Q63.** What is TF-IDF? When would you use it?

**A:** Term Frequency-Inverse Document Frequency. Weights a word by how often it appears in a document (TF) vs. how rare it is across all documents (IDF). Words appearing everywhere (the, is) get low weight; distinctive words get high weight. Use for: text classification, keyword extraction, basic information retrieval before embeddings.

---

**Q64.** What is RAPIDS? Name three libraries and their pandas/sklearn equivalents.

**A:** NVIDIA's GPU-accelerated data science stack. cuDF (≈ pandas), cuML (≈ scikit-learn), cuGraph (≈ NetworkX), cuVS/RAFT (≈ FAISS). Drop-in replacements that use GPU instead of CPU — same API, 10–100× faster on large datasets.

---

**Q65.** What is data augmentation in the context of LLMs?

**A:** Creating additional training examples from existing ones to improve model accuracy. Text augmentation: back-translation (translate to another language and back), synonym replacement, paraphrasing using another LLM, random insertion/deletion/swap. Particularly important when labeled data is scarce.

---

**Q66.** What is cross-entropy loss? Where is it used?

**A:** `-Σ y_i × log(ŷ_i)`. For classification: penalizes confident wrong predictions heavily. For LLM training: next-token prediction loss — model learns to maximize probability of the actual next token. Also called negative log-likelihood (NLL). Lower = better.

---

**Q67.** What is R² (coefficient of determination)?

**A:** Proportion of variance in y explained by the model. `R² = 1 - SS_res/SS_tot`. Range: -∞ to 1. R²=1: perfect predictions. R²=0: model is no better than predicting the mean. R²<0: model is worse than predicting the mean. Use for regression model comparison.

---

**Q68.** What is VIF and what threshold indicates a problem?

**A:** Variance Inflation Factor. Measures how much the variance of a regression coefficient is inflated due to correlation with other features. `VIF_i = 1/(1 - R²_i)` where R² is from regressing feature i on all others. VIF > 5 → moderate concern. VIF > 10 → serious multicollinearity — consider removing or combining features.

---

**Q69.** Compare PCA, t-SNE, and UMAP on four properties.

**A:**

| | PCA | t-SNE | UMAP |
|--|-----|-------|------|
| Type | Linear | Non-linear | Non-linear |
| Speed | Fast | Slow | Medium |
| Global structure | Good | Poor | Good |
| Out-of-sample | Yes | No | Yes |
| Deterministic | Yes | No | Mostly (with seed) |

---

**Q70.** What are the three common methods for missing value treatment?

**A:**

1. **Deletion** — Remove rows/cols with missing values. Use when MCAR and small %
2. **Imputation** — Fill with mean/median/mode or forward-fill
3. **Prediction** — Train a model to predict missing values from other features (KNN imputer, MICE)

---

**Q71.** What is NER (Named Entity Recognition)? Give an example with spaCy.

**A:** Automatically identify and classify named entities (people, places, organizations, dates, money) in text.

```python
import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple is buying U.K. startup for $1 billion")
for ent in doc.ents:
    print(ent.text, ent.label_)
# Apple ORG
# U.K. GPE
# $1 billion MONEY
```

---

**Q72.** What is the purpose of data augmentation, and how does it help in deep learning?

**A:** Creates additional training data by applying label-preserving transformations. Helps: (1) increase dataset size, (2) reduce overfitting, (3) improve generalization to unseen data. For images: flip, rotate, crop, color jitter. For text: synonym replacement, back-translation, paraphrase.

---

## Domain 5: Trustworthy AI (10%) — 8 cards

---

**Q73.** Name NVIDIA's five principles for Trustworthy AI.

**A:** Safety & Security, Fairness, Transparency, Privacy, Accountability.

---

**Q74.** What is the difference between algorithmic bias and selection bias?

**A:**

- **Selection bias**: Training data not representative of target population (e.g., facial recognition trained on light-skinned faces performs worse on dark-skinned faces)
- **Algorithmic bias**: The model amplifies biases present in data (e.g., hiring model learns gender bias from historical hiring patterns)

---

**Q75.** What is differential privacy?

**A:** A mathematical framework for privacy-preserving data analysis. Adds calibrated random noise to data or model outputs such that individual records cannot be identified. A mechanism M is ε-differentially private if changing one record in the dataset changes the output distribution by at most e^ε. Used in: training ML models on sensitive data (Google, Apple, OpenDP library).

---

**Q76.** What is a Model Card?

**A:** A structured document accompanying a published ML model that describes: intended use cases, training data and methodology, evaluation results across demographic groups, known limitations, ethical considerations, and out-of-scope uses. NVIDIA provides Model Card++ templates on GitHub.

---

**Q77.** What are NeMo Guardrails? What problems do they solve?

**A:** Open-source NVIDIA framework for adding programmable safety rails to LLM apps. Configured via Colang (dialogue specification language). Solves: jailbreaks, harmful content generation, off-topic responses, PII leakage, hallucination in RAG. Intercepts requests/responses without modifying the model.

---

**Q78.** What is the balance between data privacy and data consent?

**A:** Privacy protects individuals from harm caused by misuse of their data. Consent ensures users agree to how their data is collected/used. Tension: useful AI models need large datasets (privacy challenge), but users must consent (limits scale). Approaches: federated learning (train locally), differential privacy (add noise), synthetic data generation (train on fake data), clear opt-in/opt-out mechanisms.

---

**Q79.** Name two fairness metrics used in ML.

**A:**

- **Demographic parity**: P(ŷ=1 | A=0) = P(ŷ=1 | A=1) — equal positive prediction rate across groups
- **Equalized odds**: Equal true positive rate AND false positive rate across groups
- **Equal opportunity**: Equal true positive rate across groups
- **Calibration**: Model confidence equally reliable across groups

---

**Q80.** What is NVIDIA Halos?

**A:** Full-stack AI safety system for physical AI (autonomous vehicles, robotics). Unifies: vehicle architecture, AI models, chips, software, tools, and services to ensure safe development. Covers sensor fusion, redundancy, fail-safe behaviors, simulation-based validation, and real-world safety certification.

---

*Total: 80 cards | Domain 1: 24 | Domain 4: 19 | Domain 3: 18 | Domain 2: 11 | Domain 5: 8*
