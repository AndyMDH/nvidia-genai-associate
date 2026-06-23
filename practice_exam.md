# NCA-GENL Practice Exam

## NVIDIA Certified Associate: Generative AI LLM

**50 questions | 60 minutes | 4 choices per question**

Domain distribution matches official weights:

- Domain 1 (Core ML & AI): Q1–Q15 (15 questions, 30%)
- Domain 3 (Experimentation): Q16–Q26 (11 questions, 22%)
- Domain 4 (Software Development): Q27–Q39 (13 questions, 24% ≈ 26% here; adjusted to 12)
- Domain 2 (Data Analysis): Q40–Q47 (7 questions, 14%)
- Domain 5 (Trustworthy AI): Q48–Q50 extended to Q48–Q55 (5 questions, 10%)

---

## Questions

### Domain 1: Core ML & AI Knowledge

**1.** A company wants to build a chatbot that answers questions about their internal HR policies, which are updated quarterly. Which approach is MOST appropriate?

A) Pre-train a new LLM from scratch on HR documents  
B) Use RAG to retrieve current HR policy documents at inference time  
C) Fine-tune a general LLM on historical HR documents  
D) Use a frozen GPT-4 model with no modifications  

---

**2.** In the Transformer attention mechanism, `Attention(Q, K, V) = softmax(QK^T / √d_k) V`. What is the purpose of dividing by √d_k?

A) To normalize the output to a probability distribution  
B) To prevent the dot products from growing too large, which would cause vanishing gradients in softmax  
C) To reduce memory usage during training  
D) To ensure the keys and queries have the same dimensions  

---

**3.** Which Transformer architecture is BEST suited for a text classification task like sentiment analysis?

A) Decoder-only (GPT-style)  
B) Encoder-Decoder (T5-style)  
C) Encoder-only (BERT-style)  
D) Any architecture performs equally well for classification  

---

**4.** What is LoRA, and what makes it more efficient than full fine-tuning?

A) A new training algorithm that uses less data  
B) A method that adds low-rank matrices to frozen weights; only those small matrices are trained (~0.1–1% of parameters)  
C) A quantization technique that reduces model size  
D) A data augmentation approach for NLP tasks  

---

**5.** A developer is building a RAG pipeline. After chunking and embedding documents, what is the next step?

A) Tokenize the user's query  
B) Store the embeddings in a vector database and index them for similarity search  
C) Fine-tune the LLM on the embedded documents  
D) Send the embeddings directly to the LLM  

---

**6.** Which prompting strategy provides labeled examples in the prompt to guide the model's output format?

A) Zero-shot prompting  
B) Chain-of-thought prompting  
C) Few-shot prompting  
D) System prompt  

---

**7.** What is the primary difference between BERT and GPT architectures?

A) BERT uses more parameters than GPT  
B) BERT uses bidirectional attention while GPT uses causal (left-to-right) attention  
C) GPT is pretrained while BERT is not  
D) BERT can only do text classification; GPT can only do generation  

---

**8.** An embedding model converts a sentence into a 768-dimensional vector. What does the similarity between two such vectors indicate?

A) Whether the sentences have the same length  
B) The edit distance between the sentences  
C) The semantic similarity between the sentences' meanings  
D) Whether the sentences were produced by the same author  

---

**9.** BERT was pretrained using which two tasks?

A) Next-token prediction and text classification  
B) Masked Language Modeling (MLM) and Next Sentence Prediction (NSP)  
C) Question answering and named entity recognition  
D) Sentiment analysis and translation  

---

**10.** Which of the following is NOT a benefit of RAG compared to fine-tuning?

A) Cheaper to update (just add new documents to the vector DB)  
B) Provides source citations for generated answers  
C) Better at changing the model's tone and personality  
D) Reduces hallucination by grounding responses in retrieved text  

---

**11.** A developer wants to implement stratified k-fold cross-validation in Python. Which class should they use?

A) `sklearn.model_selection.KFold`  
B) `sklearn.model_selection.StratifiedKFold`  
C) `sklearn.model_selection.ShuffleSplit`  
D) `sklearn.model_selection.GroupKFold`  

---

**12.** What is transfer learning in the context of LLMs?

A) Moving a trained model from one GPU to another  
B) Taking a model pretrained on large data and adapting it for a specific task with less task-specific data  
C) Transferring training data between different model providers  
D) Converting a model from one framework (e.g., PyTorch) to another (e.g., TensorFlow)  

---

**13.** Which activation function is most commonly used in modern LLMs like LLaMA?

A) ReLU  
B) Sigmoid  
C) SiLU/Swish  
D) Tanh  

---

**14.** In the context of LLMs, what is "parametric knowledge"?

A) The knowledge stored in the prompt at inference time  
B) Knowledge retrieved from external databases at runtime  
C) Facts and patterns baked into the model's weights during training  
D) User-provided context in the conversation  

---

**15.** When curating a dataset for a RAG system, which Python package is MOST appropriate for named entity recognition to identify entities to index?

A) NumPy  
B) spaCy  
C) matplotlib  
D) cuDF  

---

### Domain 3: Experimentation

**16.** You are comparing two LLMs on a customer support task. Model A achieves 82% accuracy and Model B achieves 84% accuracy. What additional information do you need before concluding that Model B is better?

A) The size of the models  
B) Statistical significance (e.g., p-value from a significance test) and confidence intervals  
C) The training data used for each model  
D) The inference latency of each model  

---

**17.** What are the THREE steps of RLHF in the correct order?

A) Pre-training → RLHF → Fine-tuning  
B) SFT → Train Reward Model → PPO Fine-Tuning  
C) PPO Training → SFT → Reward Model  
D) Data Collection → Cross-Validation → Model Deployment  

---

**18.** In RLHF, what is the purpose of the KL divergence penalty added to the PPO objective?

A) To speed up training by reducing gradient computation  
B) To prevent the RL-optimized model from drifting too far from the original SFT model (reward hacking)  
C) To reduce the model's memory footprint during RL training  
D) To ensure the reward model scores outputs consistently  

---

**19.** A RAG system frequently returns answers that are factually correct but not related to the user's question. Which RAG evaluation metric is MOST relevant?

A) Faithfulness  
B) Answer Relevance  
C) Context Recall  
D) BLEU Score  

---

**20.** What is an LLM "hallucination"?

A) When the model generates text in a different language than expected  
B) When the model generates factually incorrect but plausible-sounding text  
C) When the model runs out of context window and begins repeating text  
D) When the model refuses to answer a question  

---

**21.** The GLUE benchmark is used to evaluate language models. What does GLUE stand for?

A) Generalized Language Understanding Evaluation  
B) General Language Understanding Evaluation  
C) GPU-accelerated Language Understanding Experiments  
D) Generative Language Utility Evaluation  

---

**22.** You are running an A/B test comparing two LLM prompts. After 1,000 trials, your p-value is 0.03. What can you conclude?

A) Model B is definitively better; deploy it immediately  
B) The difference is statistically significant at α=0.05, but you should also assess practical significance  
C) The result is not statistically significant; continue testing  
D) The models perform identically  

---

**23.** Which metric is MOST appropriate for evaluating a machine translation system?

A) ROUGE-L  
B) BERTScore  
C) BLEU  
D) Perplexity  

---

**24.** What is zero-shot classification?

A) Classifying text without any preprocessing  
B) Classifying text into categories the model has never explicitly trained on, using only the category description  
C) Running classification with no examples in the training set  
D) Classifying with 0% confidence threshold  

---

**25.** You want to evaluate how well your LLM "knows" English grammar. Which GLUE sub-task is designed for this?

A) SST-2 (Stanford Sentiment Treebank)  
B) CoLA (Corpus of Linguistic Acceptability)  
C) MNLI (Multi-Genre NLI)  
D) STS-B (Semantic Textual Similarity)  

---

**26.** DPO (Direct Preference Optimization) differs from RLHF primarily in that:

A) DPO requires much more training data than RLHF  
B) DPO eliminates the need for a separate reward model and RL loop  
C) DPO only works for small models (<7B parameters)  
D) DPO cannot be used for conversational AI  

---

### Domain 4: Software Development

**27.** Which LangChain component is responsible for maintaining conversation history across multiple turns?

A) PromptTemplate  
B) Tool  
C) Memory  
D) Retriever  

---

**28.** You want to build a LangChain RAG pipeline. In what order should these steps occur?

A) Embed → Load → Split → Store → Query  
B) Load → Split → Embed → Store → Query  
C) Query → Embed → Store → Load → Split  
D) Split → Load → Query → Store → Embed  

---

**29.** Which HuggingFace `pipeline()` task would you use to automatically identify people, organizations, and locations in a text document?

A) `text-classification`  
B) `zero-shot-classification`  
C) `ner` (token-classification)  
D) `question-answering`  

---

**30.** You need to deploy three different AI models (a classifier, an embedding model, and a reranker) with a REST API and dynamic batching. Which NVIDIA tool is MOST appropriate?

A) TensorRT-LLM  
B) NeMo  
C) NVIDIA Triton Inference Server (Dynamo-Triton)  
D) RAPIDS cuML  

---

**31.** What is ONNX and why is it useful for LLM deployment?

A) A Python library for training neural networks  
B) An open format for representing ML models that enables portability between frameworks and runtimes  
C) An NVIDIA-specific model format for TensorRT optimization only  
D) A data format for storing training datasets  

---

**32.** A 13B parameter model loaded in FP16 precision requires approximately how much GPU memory?

A) 6.5 GB  
B) 13 GB  
C) 26 GB  
D) 52 GB  

---

**33.** What problem does in-flight (continuous) batching solve?

A) It compresses model weights to reduce memory  
B) It prevents GPU memory from running out of space  
C) It evicts completed requests immediately so new requests can join the batch mid-execution, improving GPU utilization  
D) It reorders input tokens for faster attention computation  

---

**34.** In Triton Inference Server, what is the purpose of the `config.pbtxt` file?

A) Stores the model weights  
B) Defines the model name, backend, input/output tensor shapes, and batching configuration  
C) Contains the Python inference script  
D) Lists all deployed models in the repository  

---

**35.** What is the difference between HuggingFace `AutoModel` and `AutoModelForCausalLM`?

A) AutoModel loads the full model; AutoModelForCausalLM loads only the decoder  
B) AutoModel returns base hidden states; AutoModelForCausalLM adds a language model head for next-token prediction  
C) AutoModelForCausalLM is faster; AutoModel is more accurate  
D) There is no difference; they are interchangeable  

---

**36.** NCCL AllReduce is used in distributed training. What does it do?

A) Loads model weights from disk to GPU memory  
B) Aggregates gradients across all GPUs so each GPU applies the same weight update  
C) Reduces model size by pruning unused weights  
D) Coordinates data loading across multiple CPUs  

---

**37.** Which of the following is a key feature of TensorRT-LLM compared to standard PyTorch inference?

A) It supports only encoder-only models  
B) It provides FP8 precision, in-flight batching, and speculative decoding with optimized CUDA kernels  
C) It requires models to be converted to ONNX format before use  
D) It only works on NVIDIA A100 GPUs  

---

**38.** A developer needs to export a PyTorch model for use with Triton's ONNX backend. Which function should they use?

A) `model.save_pretrained("model_dir")`  
B) `torch.onnx.export(model, dummy_input, "model.onnx")`  
C) `torch.save(model.state_dict(), "model.pt")`  
D) `model.to_torchscript("model.ts")`  

---

**39.** LangGraph extends LangChain. What is LangGraph's primary advantage?

A) It provides pre-built prompt templates  
B) It enables stateful, cyclic agent workflows with loops and conditional branches  
C) It includes a vector database for local storage  
D) It automatically fine-tunes models based on feedback  

---

### Domain 2: Data Analysis

**40.** You are comparing two regression models. Model A has R²=0.85; Model B has R²=0.72. What does this tell you?

A) Model A explains 85% of the variance in the target; Model B explains 72%  
B) Model A is 85% accurate; Model B is 72% accurate  
C) Model A has 85% precision; Model B has 72% precision  
D) Model A made 85% fewer errors than Model B  

---

**41.** For a highly imbalanced classification dataset (99% negative, 1% positive), which metric is MOST informative?

A) Accuracy  
B) F1 Score  
C) Training loss  
D) Model size  

---

**42.** What is the advantage of lemmatization over stemming?

A) Lemmatization is faster  
B) Lemmatization produces actual dictionary words, while stemming may produce non-words  
C) Stemming is more accurate  
D) Lemmatization works without a language model  

---

**43.** Which RAPIDS library is the GPU-accelerated equivalent of pandas?

A) cuML  
B) cuGraph  
C) cuDF  
D) cuVS  

---

**44.** A feature has a VIF of 15. What does this indicate, and what should you do?

A) The feature is important; keep it  
B) The feature has serious multicollinearity; consider removing or combining it with correlated features  
C) The feature has low variance; remove it  
D) The feature's VIF is below the threshold; no action needed  

---

**45.** Which NLP preprocessing technique maps "running", "runs", and "ran" all to "run" by understanding grammatical context?

A) Stemming  
B) TF-IDF  
C) Lemmatization  
D) Tokenization  

---

**46.** Which dimensionality reduction method is BEST for creating a 2D visualization that preserves cluster structure but does NOT support projecting new data points?

A) PCA  
B) t-SNE  
C) UMAP  
D) RAPIDS cuML KNN  

---

**47.** You want to evaluate a text summarization model. Which metric would you use?

A) BLEU  
B) ROUGE  
C) AUC-ROC  
D) RMSE  

---

### Domain 5: Trustworthy AI

**48.** NVIDIA's principle of "Transparency" in Trustworthy AI primarily means:

A) Publishing the model's source code  
B) Making AI systems understandable — explaining in non-technical language how outputs are produced  
C) Sharing all training data with users  
D) Providing real-time monitoring dashboards  

---

**49.** Which of the following BEST describes selection bias in an AI training dataset?

A) The model learns spurious correlations from noise in labels  
B) The training data is not representative of the real-world population the model will serve  
C) The model's predictions are biased toward the majority class  
D) Training and test data come from the same distribution  

---

**50.** Which NVIDIA tool adds programmable safety rails to LLM applications — for example, blocking harmful requests — WITHOUT modifying model weights?

A) NVIDIA Halos  
B) NeMo Guardrails  
C) TensorRT-LLM  
D) RAPIDS cuML  

---

**51.** Data privacy in AI refers to:

A) Encrypting model weights to prevent copying  
B) Protecting individuals from harm caused by misuse of their personal information during data collection, training, or deployment  
C) Limiting API access to authorized users only  
D) Storing training data on private cloud servers  

---

**52.** A facial recognition system performs 15% worse on dark-skinned faces than on light-skinned faces. This is MOST likely an example of:

A) Algorithmic bias due to a flawed loss function  
B) Selection bias in the training dataset (underrepresentation of dark-skinned individuals)  
C) Measurement error in the test set  
D) Overfitting to the majority class  

---

**53.** What is the primary goal of differential privacy in ML?

A) Improve model accuracy on minority classes  
B) Ensure that individual data records cannot be identified from the model or its outputs  
C) Reduce training data requirements  
D) Prevent unauthorized access to the model API  

---

**54.** Which of the following is the BEST way to document a model's limitations, training data sources, and known biases?

A) README file in the project repository  
B) Model Card  
C) API documentation  
D) System prompt  

---

**55.** An AI system makes loan approval decisions. It approves loans for men at a higher rate than equally qualified women. Which fairness metric has been violated?

A) Accuracy parity  
B) Demographic parity (equal positive prediction rate across groups)  
C) Loss function equivalence  
D) Perplexity threshold  

---

## Answer Key with Explanations

| Q | Answer | Domain | Key Concept |
|---|--------|--------|-------------|
| 1 | B | D1 | RAG for dynamic, updatable data |
| 2 | B | D1 | Attention scaling prevents softmax saturation |
| 3 | C | D1 | Encoder-only = BERT, best for classification |
| 4 | B | D1 | LoRA adds low-rank matrices; 0.1–1% trainable |
| 5 | B | D1 | Embeddings → vector DB → indexed |
| 6 | C | D1 | Few-shot = examples in prompt |
| 7 | B | D1 | BERT bidirectional; GPT causal/unidirectional |
| 8 | C | D1 | Cosine similarity = semantic similarity |
| 9 | B | D1 | BERT pretraining: MLM + NSP |
| 10 | C | D1 | RAG doesn't change model tone (fine-tuning does) |
| 11 | B | D1 | StratifiedKFold preserves class proportions |
| 12 | B | D1 | Transfer learning: pretrained → adapt |
| 13 | C | D1 | SiLU/Swish used in LLaMA, modern LLMs |
| 14 | C | D1 | Parametric = baked into weights at training |
| 15 | B | D1 | spaCy for NER |
| 16 | B | D3 | Need p-value and confidence intervals |
| 17 | B | D3 | RLHF: SFT → Reward Model → PPO |
| 18 | B | D3 | KL penalty prevents reward hacking / drift |
| 19 | B | D3 | Answer Relevance = is answer related to question? |
| 20 | B | D3 | Hallucination = plausible but false generation |
| 21 | B | D3 | General Language Understanding Evaluation |
| 22 | B | D3 | p<0.05 = statistically significant; check practical significance too |
| 23 | C | D3 | BLEU for machine translation |
| 24 | B | D3 | Zero-shot classification: no training examples |
| 25 | B | D3 | CoLA tests grammatical acceptability |
| 26 | B | D3 | DPO: no separate reward model or RL |
| 27 | C | D4 | Memory = conversation history |
| 28 | B | D4 | Load → Split → Embed → Store → Query |
| 29 | C | D4 | NER pipeline task |
| 30 | C | D4 | Triton for multi-model REST + dynamic batching |
| 31 | B | D4 | ONNX = cross-framework portability |
| 32 | C | D4 | 13B × 2 bytes = 26 GB (FP16) |
| 33 | C | D4 | In-flight batching: evict done, add new requests |
| 34 | B | D4 | config.pbtxt = model configuration |
| 35 | B | D4 | AutoModelForCausalLM adds LM head for generation |
| 36 | B | D4 | AllReduce aggregates gradients across all GPUs |
| 37 | B | D4 | TensorRT-LLM: FP8, in-flight batching, speculative |
| 38 | B | D4 | torch.onnx.export() for ONNX conversion |
| 39 | B | D4 | LangGraph: cyclic/stateful agent workflows |
| 40 | A | D2 | R² = proportion of variance explained |
| 41 | B | D2 | F1 best for imbalanced; accuracy is misleading |
| 42 | B | D2 | Lemmatization → real dictionary words |
| 43 | C | D2 | cuDF = GPU pandas |
| 44 | B | D2 | VIF > 10 = serious multicollinearity |
| 45 | C | D2 | Lemmatization handles morphology |
| 46 | B | D2 | t-SNE: best clusters; no out-of-sample |
| 47 | B | D2 | ROUGE for summarization |
| 48 | B | D5 | Transparency = explainability |
| 49 | B | D5 | Selection bias = unrepresentative training data |
| 50 | B | D5 | NeMo Guardrails = programmatic LLM safety rails |
| 51 | B | D5 | Data privacy = protecting personal info |
| 52 | B | D5 | Underrepresentation of minority group in training = selection bias |
| 53 | B | D5 | Differential privacy = cannot identify individuals |
| 54 | B | D5 | Model Card documents limitations and bias |
| 55 | B | D5 | Demographic parity = equal positive rate across groups |

---

## Score Interpretation

| Score | Result | Action |
|-------|--------|--------|
| 45–50 (90–100%) | Excellent | Ready to sit the exam |
| 40–44 (80–89%) | Good | Review missed questions by domain |
| 35–39 (70–79%) | Passing range | Study weak domains more |
| < 35 (< 70%) | Needs more study | Re-read study guide for weak domains |

---

## Domain Score Breakdown

After completing the exam, calculate your score by domain:

- **Domain 1 (Q1–Q15):** __ / 15
- **Domain 3 (Q16–Q26):** __ / 11
- **Domain 4 (Q27–Q39):** __ / 13
- **Domain 2 (Q40–Q47):** __ / 8
- **Domain 5 (Q48–Q55):** __ / 8

Prioritize studying domains where your score is below 70%.
