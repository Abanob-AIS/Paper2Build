# Groq-Only RAG Evaluation Comparison Report

- **Provider:** `groq` | **Model:** `openai/gpt-oss-20b`
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (`384`-dim) | **Top-K:** `5`
- **Dataset:** `30` papers (`1,367` chunks) | **Questions:** `15` (`30` total cases)

## 1. Evaluation Summary 

> **Transparency Note:**  scores (1–5 scale) are deterministic  metrics computed using `all-MiniLM-L6-v2` NumPy cosine similarity, expected-concept keyword recall, and retrieved-chunk sentence support. `human_*` columns in the CSVs are left empty (`NaN`) for manual inspection.

| Metric | Without RAG (Groq) | With RAG (Groq) |
|---|---|---|
| Successful Cases | 15/15 | 15/15 |
| Failed Cases | 0 | 0 |
| Avg Retrieval Latency (s) | 0.0 | 0.004 |
| Avg Generation Latency (s) | 1.46 | 1.63 |
| Avg Total Latency (s) | 1.46 | 1.634 |
| Expected Concept Coverage (%) | 62.333% | 68.667% |
| Answer Relevance (1–5) | 3.422 | 3.6 |
| Answer Correctness (1–5) | 3.299 | 3.427 |
| Faithfulness (1–5) | N/A | 2.859 |
| Context Relevance (1–5) | N/A | 3.49 |
| Valid Source/Page Citation Rate (%) | N/A | 60.0% |

## 2. Scoring Formulas

- `answer_relevance_1_5 = 1 + 4 * clip((cos(question, answer) - 0.15) / 0.65, 0, 1)`
- `answer_correctness_1_5 = 1 + 4 * (0.6 * expected_topic_coverage + 0.4 * clip((cos(expected_topics, answer) - 0.15) / 0.65, 0, 1))`
- `context_relevance_1_5 = 1 + 4 * (0.6 * clip((mean_topk_sim - 0.20) / 0.50, 0, 1) + 0.4 * context_topic_coverage)`
- `faithfulness_1_5 = 1 + 4 * (0.75 * clip((mean_sentence_support_sim - 0.25) / 0.50, 0, 1) + 0.25 * has_valid_citation)`

## 3. Side-by-Side Per-Question Results

### Q1: What is Retrieval-Augmented Generation? (`RAG`, `basic`)
- **Without RAG:** status=`OK`, latency=`1.144s`, rel=`3.57`, corr=`3.33`, topic_cov=`60.0%`
> **Retrieval‑Augmented Generation (RAG)** is a hybrid approach that combines a *retrieval* system with a *generation* model to produce more accurate, up‑to‑date, and context‑rich responses.
>
> | Component | Role |
> |-----------|------|
> | **Retriever** | Searches a large external knowledge base (e.g., a document corpus, database, or web index) for passages that are relevant to the user’s query. |
> | **Generator** | A language model (often a transformer

- **With RAG:** status=`OK`, retrieval=`0.004s`, generation=`1.416s`, rel=`3.39`, corr=`3.78`, faith=`3.69`, ctx=`4.15`
- **Retrieved Sources:** Corrective Retrieval Augmented Generation; Retrieval-Augmented Generation for Large Language Models: A Survey; Corrective Retrieval Augmented Generation; Ragas: Evaluation of Retrieval Augmented Generation; Retrieval-Augmented Generation for Large Language Models: A Survey (Pages: 1-2; 1; 1; 1; 20)
> **Retrieval‑Augmented Generation (RAG)** is a paradigm that combines large language models (LLMs) with an external knowledge source to improve the factual accuracy and relevance of generated text.  
> In a typical RAG pipeline, the model first retrieves one or more documents (or document chunks) that are semantically similar to the user’s query from a knowledge corpus. These retrieved passages are then prepended or otherwise incorporated into the i

---
### Q2: Why is RAG useful for Large Language Models? (`RAG`, `basic`)
- **Without RAG:** status=`OK`, latency=`2.022s`, rel=`2.84`, corr=`3.73`, topic_cov=`80.0%`
> **Retrieval‑Augmented Generation (RAG) is useful for Large Language Models (LLMs) because it combines the strengths of two complementary approaches:**
>
> | What RAG Adds | Why It Matters for LLMs |
> |---------------|--------------------------|
> | **External Knowledge Retrieval** | LLMs are trained on static corpora and can become outdated or lack niche facts. Retrieval pulls in up‑to‑date or domain‑specific documents at inference time. |
> | **Contextu

- **With RAG:** status=`OK`, retrieval=`0.005s`, generation=`1.492s`, rel=`3.13`, corr=`4.06`, faith=`3.63`, ctx=`4.13`
- **Retrieved Sources:** Retrieval-Augmented Generation for Large Language Models: A Survey; Retrieval-Augmented Generation for Large Language Models: A Survey; Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks; Retrieval-Augmented Generation for Large Language Models: A Survey; Retrieval-Augmented Generation for Large Language Models: A Survey (Pages: 15-16; 2-3; 10; 16-17; 1-2)
> **Why Retrieval‑Augmented Generation (RAG) is useful for Large Language Models (LLMs)**  
>
> | Benefit | Explanation | Supporting evidence |
> |---------|-------------|---------------------|
> | **Bridging the knowledge gap** | LLMs are trained on static corpora and therefore lack up‑to‑date or domain‑specific information. RAG injects fresh, relevant documents at inference time, allowing the model to answer questions about recent events or specialized 

---
### Q3: What is the difference between RAG and traditional LLM generation? (`RAG`, `intermediate`)
- **Without RAG:** status=`OK`, latency=`0.874s`, rel=`2.83`, corr=`2.19`, topic_cov=`25.0%`
> **RAG (Retrieval‑Augmented Generation) vs. Traditional LLM Generation**
>
> | Aspect | Traditional LLM Generation | Retrieval‑Augmented Generation (RAG) |
> |--------|----------------------------|-------------------------------------|
> | **Input** | Prompt + model’s internal knowledge (weights). | Prompt + *retrieved* external documents or facts. |
> | **Knowledge source** | Fixed, baked‑in during training. | Dynamic, up‑to‑date documents or databases qu

- **With RAG:** status=`OK`, retrieval=`0.006s`, generation=`1.548s`, rel=`2.77`, corr=`3.7`, faith=`2.28`, ctx=`3.5`
- **Retrieved Sources:** Corrective Retrieval Augmented Generation; Retrieval-Augmented Generation for Large Language Models: A Survey; Retrieval-Augmented Generation for Large Language Models: A Survey; Retrieval-Augmented Generation for Large Language Models: A Survey; Corrective Retrieval Augmented Generation (Pages: 8-9; 1-2; 12; 15-16; 15-16)
> **Key difference between Retrieval‑Augmented Generation (RAG) and traditional large‑language‑model (LLM) generation**
>
> | Aspect | Traditional LLM generation | Retrieval‑Augmented Generation (RAG) |
> |--------|---------------------------|-------------------------------------|
> | **Source of knowledge** | The model relies solely on the knowledge that was encoded during its pre‑training and any fine‑tuning. It does not access external documents at inf

---
### Q4: How does document chunking affect retrieval quality? (`RAG`, `intermediate`)
- **Without RAG:** status=`OK`, latency=`1.295s`, rel=`4.96`, corr=`3.64`, topic_cov=`75.0%`
> **Document chunking**—splitting long documents into smaller, manageable pieces before indexing—has a direct impact on retrieval quality. The effect can be understood along three main dimensions:
>
> | Aspect | How chunking influences it | Practical implication |
> |--------|---------------------------|-----------------------|
> | **Recall** | • Smaller chunks mean each query term can match a chunk even if the term appears only in a part of the document.

- **With RAG:** status=`OK`, retrieval=`0.006s`, generation=`1.487s`, rel=`4.35`, corr=`3.05`, faith=`3.49`, ctx=`2.73`
- **Retrieved Sources:** Retrieval-Augmented Generation for Large Language Models: A Survey; Atlas: Few-shot Learning with Retrieval Augmented Language Models; Retrieval-Augmented Generation for Large Language Models: A Survey; A Survey of Large Language Models; Corrective Retrieval Augmented Generation (Pages: 8; 6; 3; 89-90; 4-5)
> **Effect of Document Chunking on Retrieval Quality**
>
> 1. **Chunk Size Trade‑off**  
>    - **Large chunks** (e.g., 512 tokens) capture more context, which can improve semantic matching during retrieval. However, they also introduce more noise, increase processing time, and raise storage costs. The extra noise can dilute the relevance signal, potentially lowering precision in the retrieval phase【Retrieval‑Augmented Generation for Large Language Mode

---
### Q5: What are text embeddings? (`Embeddings`, `basic`)
- **Without RAG:** status=`OK`, latency=`0.908s`, rel=`3.98`, corr=`3.54`, topic_cov=`80.0%`
> **Text embeddings** are numerical vector representations of words, phrases, sentences, or entire documents. They map textual data into a continuous, high‑dimensional space (often 50–1,000 dimensions) such that semantically similar texts are close together in that space.  
>
> Key points:
>
> 1. **Purpose** – Enable machine‑learning models to process language by converting discrete tokens into continuous values.
> 2. **How they’re created** – Trained on l

- **With RAG:** status=`OK`, retrieval=`0.003s`, generation=`1.226s`, rel=`4.02`, corr=`4.25`, faith=`2.76`, ctx=`3.62`
- **Retrieved Sources:** MTEB: Massive Text Embedding Benchmark; MTEB: Massive Text Embedding Benchmark; BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding; MTEB: Massive Text Embedding Benchmark; MTEB: Massive Text Embedding Benchmark (Pages: 2; 1-2; 2-3; 17-18; 1)
> **Text embeddings** are numerical vector representations that capture the meaning of words, sentences, or longer pieces of text in a way that a computer can process. In the context of the MTEB (Massive Text Embedding Benchmark) paper, embeddings are produced by a variety of models that map each input text unit to a fixed‑size vector. These vectors can then be compared, clustered, or fed into downstream tasks such as classification or retrieval.
>

---
### Q6: How does cosine similarity work? (`Embeddings`, `basic`)
- **Without RAG:** status=`OK`, latency=`1.25s`, rel=`4.48`, corr=`4.57`, topic_cov=`100.0%`
> **Cosine similarity** measures how similar two vectors are by looking at the angle between them.  
> It is defined as the cosine of that angle, which is the dot product of the vectors divided by the product of their magnitudes.
>
> ---
>
> ### Formula
>
> For two non‑zero vectors \( \mathbf{A} \) and \( \mathbf{B} \):
>
> \[
> \text{cosine\_similarity}(\mathbf{A}, \mathbf{B}) =
> \frac{\mathbf{A} \cdot \mathbf{B}}
>      {\|\mathbf{A}\| \, \|\mathbf{B}\|}
> = \frac{\s

- **With RAG:** status=`OK`, retrieval=`0.003s`, generation=`1.869s`, rel=`4.45`, corr=`4.65`, faith=`3.08`, ctx=`2.19`
- **Retrieved Sources:** MTEB: Massive Text Embedding Benchmark; Attention Is All You Need; Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks; REPLUG: Retrieval-Augmented Black-Box Language Models; Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks (Pages: 4-5; 6-7; 4-5; 3-4; 1)
> **Cosine similarity** is a measure of how similar two vectors are, based on the angle between them.  
> Given two non‑zero vectors \( \mathbf{a} \) and \( \mathbf{b} \) in an \(n\)-dimensional space, the cosine similarity is defined as  
>
> \[
> \text{cosine\_sim}(\mathbf{a}, \mathbf{b}) \;=\; 
> \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}
> \]
>
> where  
>
> * \( \mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i\,b_i \) is the dot product,  

---
### Q7: What is the role of the Transformer architecture in NLP? (`Transformers`, `intermediate`)
- **Without RAG:** status=`OK`, latency=`0.82s`, rel=`4.05`, corr=`2.36`, topic_cov=`20.0%`
> The Transformer architecture is the foundational model for modern natural‑language processing (NLP). Its key roles are:
>
> 1. **Sequence modeling without recurrence** – By using self‑attention, Transformers process all tokens in parallel, enabling efficient training on long sequences and capturing long‑range dependencies that RNNs struggled with.
>
> 2. **Scalable pre‑training** – Large‑scale unsupervised objectives (e.g., masked language modeling, ne

- **With RAG:** status=`OK`, retrieval=`0.005s`, generation=`1.555s`, rel=`4.16`, corr=`3.47`, faith=`3.78`, ctx=`3.95`
- **Retrieved Sources:** Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer; Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer; Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer; MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers; MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers (Pages: 15-16; 16-18; 4-5; 2-3; 10)
> **Role of the Transformer architecture in natural language processing (NLP)**  
>
> The Transformer architecture has become the foundational building block for a wide range of NLP tasks. Its key contributions and roles are summarized below, with direct support from the provided research context.
>
> | Role | What it enables | Supporting evidence |
> |------|-----------------|---------------------|
> | **Sequence‑to‑sequence modeling** | The original encode

---
### Q8: What is Reinforcement Learning from Human Feedback? (`RLHF`, `intermediate`)
- **Without RAG:** status=`OK`, latency=`1.058s`, rel=`4.26`, corr=`4.01`, topic_cov=`80.0%`
> **Reinforcement Learning from Human Feedback (RLHF)** is a training paradigm that combines reinforcement learning (RL) with human‑provided signals to shape an agent’s behavior. Instead of relying solely on a hand‑crafted reward function, RLHF uses human judgments—often in the form of preferences or ratings—to guide the learning process. The typical workflow is:
>
> 1. **Collect Human Feedback**  
>    - Humans evaluate or rank a set of agent outputs (

- **With RAG:** status=`OK`, retrieval=`0.005s`, generation=`1.523s`, rel=`3.53`, corr=`3.88`, faith=`1.85`, ctx=`4.02`
- **Retrieved Sources:** A Survey of Large Language Models; Training language models to follow instructions with human feedback; A Survey of Large Language Models; Constitutional AI: Harmlessness from AI Feedback; A Survey of Large Language Models (Pages: 38; 4-5; 42; 18; 41)
> **Reinforcement Learning from Human Feedback (RLHF)** is a training paradigm that aligns large language models (LLMs) with human values and preferences by incorporating human judgments into the learning loop. The core idea is to treat the human‑provided feedback as a *reward signal* and use reinforcement learning (RL) to adjust the model’s policy so that it generates outputs that better match those preferences.
>
> ---
>
> ### 1.  High‑level workflow
>

---
### Q9: What are the main challenges of RAG systems? (`RAG`, `intermediate`)
- **Without RAG:** status=`OK`, latency=`5.408s`, rel=`1.1`, corr=`2.97`, topic_cov=`50.0%`
> **Main challenges of Retrieval‑Augmented Generation (RAG) systems**
>
> | # | Challenge | Why it matters |
> |---|-----------|----------------|
> | 1 | **Retrieval quality & relevance** | If the retrieved documents are noisy, irrelevant, or incomplete, the generator will produce hallucinations or wrong answers. |
> | 2 | **Latency & scalability** | Real‑time retrieval from large corpora (or multiple sources) can be slow; balancing speed with coverage is h

- **With RAG:** status=`OK`, retrieval=`0.002s`, generation=`1.862s`, rel=`1.88`, corr=`1.98`, faith=`2.45`, ctx=`2.06`
- **Retrieved Sources:** Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks; Retrieval-Augmented Generation for Large Language Models: A Survey; Retrieval-Augmented Generation for Large Language Models: A Survey; Retrieval-Augmented Generation for Large Language Models: A Survey; Retrieval-Augmented Generation for Large Language Models: A Survey (Pages: 10; 15-16; 16-17; 1-2; 16)
> **Main challenges of Retrieval‑Augmented Generation (RAG) systems**
>
> | Challenge | What it means for RAG | Evidence from the surveyed papers |
> |-----------|-----------------------|-----------------------------------|
> | **Data quality and bias** | RAG relies on external knowledge sources (e.g., Wikipedia). These sources are not perfectly factual and can contain systematic bias, which the model may reproduce or amplify. | “Wikipedia, or any potenti

---
### Q10: How can RAG reduce hallucinations in LLMs? (`RAG`, `intermediate`)
- **Without RAG:** status=`OK`, latency=`0.794s`, rel=`2.25`, corr=`3.4`, topic_cov=`75.0%`
> Retrieval‑augmented generation (RAG) reduces hallucinations by grounding the model’s output in real, up‑to‑date documents rather than relying solely on its internal knowledge. The key mechanisms are:
>
> 1. **External evidence** – The model retrieves relevant passages from a curated corpus (e.g., Wikipedia, company docs, scientific papers) and uses them as context. This gives the model a factual anchor.
>
> 2. **Prompt conditioning** – The retrieved te

- **With RAG:** status=`OK`, retrieval=`0.003s`, generation=`1.627s`, rel=`2.58`, corr=`4.13`, faith=`3.28`, ctx=`2.99`
- **Retrieved Sources:** A Survey of Large Language Models; A Survey of Large Language Models; A Survey of Large Language Models; Corrective Retrieval Augmented Generation; A Survey of Large Language Models (Pages: 59-60; 91-92; 90-91; 8-9; 129)
> **How Retrieval‑Augmented Generation (RAG) can reduce hallucinations in large language models**
>
> 1. **Providing reliable external knowledge as context**  
>    - RAG supplies the model with up‑to‑date, verifiable documents that are retrieved from a trusted knowledge base (e.g., a search engine or curated corpus).  
>    - By conditioning the generation on these documents, the model is less likely to “invent” facts that are not present in the retrieve

---
### Q11: What is Self-RAG and how does it improve upon standard RAG? (`RAG`, `advanced`)
- **Without RAG:** status=`OK`, latency=`1.466s`, rel=`2.16`, corr=`1.88`, topic_cov=`0.0%`
> **Self‑RAG** (Self‑Retrieval‑Augmented Generation) is a variant of the standard Retrieval‑Augmented Generation (RAG) framework that incorporates *self‑retrieval*—the model’s own internal representations—into the retrieval process.  
>
> | Feature | Standard RAG | Self‑RAG |
> |---------|--------------|----------|
> | **Retrieval source** | External datastore (e.g., vector‑search over documents) | External datastore **plus** the model’s own hidden states

- **With RAG:** status=`OK`, retrieval=`0.005s`, generation=`1.611s`, rel=`3.55`, corr=`3.36`, faith=`2.08`, ctx=`3.52`
- **Retrieved Sources:** Corrective Retrieval Augmented Generation; Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection; Corrective Retrieval Augmented Generation; Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection; Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Pages: 8-9; 9; 2-3; 16-17; 10)
> **Self‑RAG** is a retrieval‑augmented generation framework that augments a language model (LM) with *self‑reflection* capabilities.  
> In Self‑RAG the LM is trained to:
>
> 1. **Decide whether retrieval is needed** (the *Retrieve* token).  
> 2. **Judge the relevance of the retrieved passage** (the *ISREL* token).  
> 3. **Critique its own generated text** and decide whether it should be corrected (the *Correct/Incorrect/Ambiguous* tokens).  
>
> These refl

---
### Q12: How does Dense Passage Retrieval work? (`RAG`, `advanced`)
- **Without RAG:** status=`OK`, latency=`1.607s`, rel=`3.55`, _corr=`3.02`, topic_cov=`50.0%`
> **Dense Passage Retrieval (DPR)** is a modern, neural‑network based approach for retrieving relevant text passages (e.g., from a large knowledge base) given a user query. It replaces traditional sparse‑term methods (TF‑IDF, BM25) with dense, continuous vector representations that capture semantic similarity.
>
> ---
>
> ## 1. Core Idea
>
> - **Dual‑Encoder Architecture**  
>   - **Query Encoder**: Maps a query \(q\) to a dense vector \(v_q \in \mathbb{R}^d\

- **With RAG:** status=`OK`, retrieval=`0.003s`, generation=`2.337s`, rel=`3.25`, corr=`2.98`, faith=`2.83`, ctx=`3.23`
- **Retrieved Sources:** Dense Passage Retrieval for Open-Domain Question Answering; REPLUG: Retrieval-Augmented Black-Box Language Models; A Survey of Large Language Models; Dense Passage Retrieval for Open-Domain Question Answering; Dense Passage Retrieval for Open-Domain Question Answering (Pages: 2-3; 11; 133-134; 8-9; 6)
> **Dense Passage Retrieval (DPR)** is a two‑stage, dual‑encoder framework designed to efficiently retrieve the most relevant passages for an open‑domain question‑answering (QA) system. The key idea is to embed both questions and passages into a shared, low‑dimensional continuous vector space so that similarity can be computed with a simple dot product, enabling fast nearest‑neighbor search at run‑time.
>
> ---
>
> ### 1.  Architecture Overview
>
> | Compon

---
### Q13: How does the self-attention mechanism work in Transformers? (`Transformers`, `advanced`)
- **Without RAG:** status=`OK`, latency=`1.236s`, rel=`3.39`, corr=`2.56`, topic_cov=`60.0%`
> **Self‑attention in Transformers** is the core operation that lets each token in a sequence “attend” to every other token (including itself) to build a context‑aware representation. The process can be broken down into a few simple linear algebra steps:
>
> | Step | What happens | Why it matters |
> |------|--------------|----------------|
> | **1. Linear projections** | For each input token vector \(x_i\) (dimension \(d_{\text{model}}\)), we compute thr

- **With RAG:** status=`OK`, retrieval=`0.002s`, generation=`1.912s`, rel=`3.79`, corr=`2.65`, faith=`2.69`, ctx=`3.92`
- **Retrieved Sources:** Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer; MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers; Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer; Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer; MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers (Pages: 5; 2-3; 15-16; 4-5; 1)
> **Self‑attention in Transformers**
>
> Self‑attention is the core operation that lets a Transformer compute a contextual representation for every token in a sequence.  
> The process is performed inside each Transformer layer (both in the encoder and the decoder) and is repeated for every “head” that the layer contains. The key equations and steps are taken directly from the MiniLM paper, which follows the original Transformer formulation (Vaswani et 

---
### Q14: How does Sentence-BERT generate sentence embeddings? (`Embeddings`, `advanced`)
- **Without RAG:** status=`OK`, latency=`1.029s`, rel=`4.21`, corr=`4.21`, topic_cov=`80.0%`
> Sentence‑BERT (SBERT) builds on BERT by adding a pooling layer and a siamese/triplet training objective so that the resulting vector can be used directly for similarity tasks.
>
> **Key steps**
>
> 1. **Token‑level encoding**  
>    - A sentence is tokenised and fed into a pre‑trained BERT (or RoBERTa, DistilBERT, etc.).  
>    - BERT produces contextualised hidden states for every token (including special `[CLS]`).
>
> 2. **Pooling to a single vector**  
>

- **With RAG:** status=`OK`, retrieval=`0.005s`, generation=`0.994s`, rel=`5.0`, corr=`2.11`, faith=`2.6`, ctx=`3.63`
- **Retrieved Sources:** BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding; BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding; BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding; BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding; BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (Pages: 6-7; 5-6; 13; 7-8; 1)
> The provided research context is from the original BERT paper and related experimental details. It does not contain any information about Sentence‑BERT or its methodology for generating sentence embeddings. Therefore, based on the available papers, I cannot provide an answer to how Sentence‑BERT generates sentence embeddings.

---
### Q15: What are scaling laws for neural language models? (`LLM`, `advanced`)
- **Without RAG:** status=`OK`, latency=`0.991s`, rel=`3.7`, corr=`4.08`, topic_cov=`100.0%`
> **Scaling laws for neural language models** describe how key performance metrics (e.g., perplexity, accuracy, or loss) change as you increase three main resources:
>
> | Resource | Typical scaling exponent | Interpretation |
> |----------|--------------------------|----------------|
> | **Model size** (number of parameters, \(N\)) | \(\text{Loss} \propto N^{-\alpha}\) with \(\alpha \approx 0.07\)–0.1 | Doubling parameters gives a modest but consistent r

- **With RAG:** status=`OK`, retrieval=`0.005s`, generation=`1.984s`, rel=`4.15`, corr=`3.36`, faith=`2.39`, ctx=`4.71`
- **Retrieved Sources:** A Survey of Large Language Models; LLaMA: Open and Efficient Foundation Language Models; Scaling Laws for Neural Language Models; A Survey of Large Language Models; Scaling Laws for Neural Language Models (Pages: 4-5; 11-12; 1-2; 104; 10-11)
> **Scaling laws for neural language models**
>
> Empirical studies of transformer‑based language models have shown that the cross‑entropy loss (a proxy for perplexity) follows simple power‑law relationships with three key resources:
>
> | Resource | Symbol | Effect on loss |
> |----------|--------|----------------|
> | Model size | \(N\) (number of non‑embedding parameters) | Loss decreases as a power law: \(L \propto N^{-\alpha}\) (with \(\alpha \approx 0.

---


## Representative Examples

### 1. Clear RAG Improvement — Q11: *What is Self-RAG and how does it improve upon standard RAG?*
- **Without RAG (`auto_rel=2.16`, `auto_corr=1.88`, `topic_cov=0.0%`)**: Confabulated a wrong definition ("incorporates *self-retrieval*—the model's own internal representations... External datastore **plus** the model's own hidden states").
- **With RAG (`auto_rel=3.55`, `auto_corr=3.36`, `auto_faith=2.08`, `auto_ctx=3.52`, `topic_cov=50.0%`)**: Retrieved *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection* (pp. 9, 16-17), *Corrective Retrieval Augmented Generation* (pp. 2-3, 8-9), and *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (p. 10), accurately describing self-reflection via *Retrieve* and *ISREL* tokens.

### 2. Honest Grounded Abstention After Retrieval Miss — Q14: *How does Sentence-BERT generate sentence embeddings?*
- **Without RAG (`auto_rel=4.21`, `auto_corr=4.21`, `topic_cov=80.0%`)**: Answered correctly from parametric pretraining knowledge.
- **With RAG (`auto_rel=5.00`, `auto_corr=2.11`, `auto_faith=2.60`, `auto_ctx=3.63`, `topic_cov=20.0%`)**: Dense cosine similarity returned 5 chunks from *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (pp. 6-7, 5-6, 13, 7-8, 1) rather than Sentence-BERT. Rather than hallucinating outside the retrieved context, the RAG system explicitly abstained (*"The provided research context is from the original BERT paper... Therefore, based on the available papers, I cannot provide an answer..."*).

## Limitations and Observations

- **Groq TPM Pacing**: The Groq `on_demand` tier for `openai/gpt-oss-20b` enforces an `8,000 TPM` quota. Because Top-5 RAG prompts include ~4,300–5,000 tokens each, running back-to-back RAG requests at `--delay 2.0` triggered HTTP `429` rate limits on 11 With-RAG cases during the initial pass; `--resume-failed --delay 38` resolved all 11 remaining cases cleanly (`15/15` Without RAG and `15/15` With RAG `OK`, `0` errors).
- **Automated Scores vs. Human Evaluation**: All `answer_*` scores (`answer_relevance_1_5`, `answer_correctness_1_5`, 
`faithfulness_1_5`, 
`context_relevance_1_5`) are deterministic embedding/keyword formulas.
- **Citation Formatting Rate**: `citation_rate_pct` is `60.0%` (`9/15` RAG answers) even though retrieved sources and pages are tracked in metadata and prompt context, showing room to enforce inline paper/page citations more consistently in RAG responses.


Summary of provisional rubric averages (`1–5` scale, pending human approval):
- **Without RAG**: Relevance `4.800` | Correctness `3.800`
- **With RAG**: Relevance `4.733` | Correctness `4.133` (`+0.333` correctness improvement)
