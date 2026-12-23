# Revision Notes

One sheet per finished lesson, written so I can come back after weeks away and rebuild the idea quickly.

## How to revise

**Before a new lesson (10 minutes):**
1. Open the sheets for the last one or two lessons.
2. Read only **"Remember these 3 things"** at the top.
3. Do the **Self-test** from memory, *then* open the answers.

**After a long break (a week or more, 30 to 45 minutes):**
1. Go through the sheets in order, from #1 down. For each, read "Remember these 3 things", then "In plain English", then redo the worked example by hand.
2. Do every Self-test.
3. For any sheet where I miss more than one question, re-run its practice file (the command is at the top of each sheet) and re-read **"Mistakes to avoid"**.

## How each sheet is laid out

| Section | What it gives me |
|---------|------------------|
| Remember these 3 things | The minimum to keep if I forget everything else |
| In plain English | The idea with no jargon, plus an everyday analogy |
| Worked example | Real numbers I can redo by hand to check I understand |
| Formulas / cheat sheet | Every symbol defined |
| My code | What I actually wrote, why each line is there, and fixes still to make |
| Where this shows up in AI engineering | Why I care, in LLM / RAG / agent terms |
| Mistakes to avoid | The errors I actually made, so I don't repeat them |
| Self-test | Questions, with answers that explain the reasoning |

## Index

| # | Lesson | Status | One-line summary | Sheet |
|---|--------|--------|------------------|-------|
| 1 | 01/14 Norms and Distances | Done 2026-10-08 (3/3) | Cosine compares direction. Unit vectors make cosine, dot and L2 agree. | [01-14](01-14-norms-and-distances.md) |
| 2 | 01/10 Dimensionality Reduction | Done 2026-10-08 (3/3) | PCA keeps the directions of largest spread. Center first. | [01-10](01-10-dimensionality-reduction.md) |
| 3 | 01/06 Probability and Distributions | Done 2026-10-10 (3/3) | Logits, then temperature, then softmax, then sample. The loss is −log p(correct). | [01-06](01-06-probability-and-distributions.md) |
| 4 | 01/09 Information Theory | Done 2026-10-11 (3/3) | Surprise = −log p. Perplexity = exp(loss). ln(V) means uniform guessing. | [01-09](01-09-information-theory.md) |
| 5 | 02/09 Model Evaluation | Done 2026-10-11 (3/3) | Precision vs recall. Turn the threshold toward the cheaper mistake. | [02-09](02-09-model-evaluation.md) |
| 6 | 02/17 Imbalanced Data | Done 2026-10-22 (3/3) | Weights, SMOTE or a threshold all move the boundary. Resample only the train fold. Judge with MCC and AUPRC. | [02-17](02-17-imbalanced-data.md) |
| 7 | 03/03 Backpropagation | Done 2026-10-22 (3/3) | Each node: input.grad += local × upstream. `+=` for reuse, reversed topo order. Sigmoid vanishes, residual `+` is a ×1 highway. | [03-03](03-03-backpropagation.md) |
| 8 | 03/05 Loss Functions | Done 2026-10-22 (3/3) | Classify with CE (gradient p − y, about 50× MSE when confidently wrong). Losses take logits. InfoNCE = softmax CE over similarities. | [03-05](03-05-loss-functions.md) |
| 9 | 05/19 Subword Tokenization | Done 2026-10-24 (3/3) | BPE merges the most frequent pairs, in order. Count tokens, never estimate. Explains strawberry, arithmetic and emoji. | [05-19](05-19-subword-tokenization.md) |
| 10 | 05/22 Embedding Models | Done 2026-10-24 (3/3) | Dense (meaning), sparse (exact codes), multi-vector (MaxSim). RRF fuses ranks. Follow the model card (prefix, re-normalise). Measure, because hybrid lost in my lab. | [05-22](05-22-embedding-models.md) |
| 11 | 05/23 Chunking for RAG | Done 2026-10-25 (3/3) | The chunk is what gets found and what gets shown. Recursive at boundaries is the default. Score hits *and* prompt tokens. Parents must be small relative to the doc. | [05-23](05-23-chunking.md) |
| 12 | 07/02 Self-Attention | Done 2026-10-26 (3/3) | softmax(QKᵀ/√d_k)·V. √d_k stops one-hot saturation. The causal mask blocks the future. Order-blind and O(n²). Torch: W.T and mask True = blocked. | [07-02](07-02-self-attention.md) |
| 13 | 07/07 GPT | Done 2026-10-27 (3/3) | Shift-by-one CE, trained in parallel, generated serially. Greedy loops. min-p adapts to the peak, top-p takes long tails (1,503 tokens on GPT-2). HF shifts labels for you. | [07-07](07-07-gpt.md) |
| 14 | 07/12 KV Cache and Flash Attention | Done 2026-10-28 (3/3) | Cache K and V (never Q). 128 KiB per token on Llama-3-8B, so cache memory decides users per GPU. Flash is exact: running max/sum, fewer HBM trips. Prefix cache = identical prefix, copied per request. | [07-12](07-12-kv-cache.md) |
| 15 | 11/01 Prompt Engineering | Done 2026-10-29 (3/3) | Role, context, constraints, format. Rules in system, data in tagged user. Prompt = schema, JSON mode = syntax (67% to 100%). Test on a case set with strict scoring and raw failures. T=0 is greedy. | [11-01](11-01-prompt-engineering.md) |
| 16 | 11/02 Few-Shot, CoT, ToT | Done 2026-10-29 (3/3) | Reasoning before the answer, or it's not CoT. On 3B: 0% to 83% with CoT. Few-shot examples set the format and length (21% fewer tokens). Self-consistency costs N×; its confidence is a routing signal. It can't fix systematic errors (use tools). | [11-02](11-02-few-shot-cot.md) |
| 17 | 11/03 Structured Outputs | Done 2026-10-30 (3/3) | Prompt < JSON mode (syntax) < schema mode (keys, types, enums) via token masking. Required + nullable, or the decoder invents values. Retry only with actionable feedback. No mode checks truth (HACKED passed). | [11-03](11-03-structured-outputs.md) |
| 18 | 11/04 Embeddings & Vector Representations | Done 2026-11-02 (3/3) | Two levers: compress (binary 32×) and skip (IVF/HNSW). Approximate search loses results silently, so measure recall vs exact offline, plus the task metric. Binary + rescore = 0.93. Under ~100k vectors, exact is faster. | [11-04](11-04-embeddings.md) |
| 19 | 11/05 Context Engineering | Done 2026-11-03 (3/3) | Fixed parts first (system, query, reserve), then docs by score (skip misfits), then history newest-first (stop at misfit). Query last, best docs at the edges. Ollama's default 2,048 window silently cut 4,645 tokens from the front, so assert seen ≥ 0.95 × sent. top-24 = 7× cost for zero gain. | [11-05](11-05-context-engineering.md) |
| 20 | 11/06 RAG | Done 2026-11-04 (3/3) | Offline (chunk, embed, store) + online (embed query, top-k, assemble, generate) share one contract. Grade the 2×2: gold retrieved × correct → success / generation / retrieval failure / suspicious, plus abstain vs hallucination. Plain "the Company" chunks 10/20; `[Company 10-K FY]` header 20/20. Wrong context → 10 confident wrong figures with citations. | [11-06](11-06-rag.md) |
| 21 | 11/07 Advanced RAG | Done 2026-11-05 (3/3) | BM25 (exact tokens: codes 16/16) and vectors (meaning: paraphrase 16/16) are blind in opposite places. RRF merge fell *below* vector (32 vs 39/48); cross-encoder rerank of the top-50 → 44/48 at 58 ms. Retrieve wide, rerank narrow. | [11-07](11-07-advanced-rag.md) |
| 22 | 11/08 LoRA & QLoRA | Done 2026-11-05 (3/3) | Frozen W + trainable B·A (B = 0 init). GPT-2: 0.24% params, Adam 2.2 MB vs 949 MB, format 40/40 like full FT (3-shot: 7/40), exact only 26/40 (digits). LoRA still forgot (ppl 26.4 → 33.6). NF4 +1.3 ppl vs int4 +3.0. Merge = same model, no overhead. | [11-08](11-08-lora.md) |
| 23 | 10/06 Instruction Tuning (SFT) | Done 2026-11-06 (3/3) | Same next-token loss, but graded only on assistant tokens + `<|im_end|>` (labels -100 elsewhere, mean over kept). Base GPT-2: 0/45 stops → SFT 45/45, 37/45 correct on unseen prompts (facts from pre-training). Masked end token: 0/45 stops. No mask: writes prompts. lr 3e-4: ppl 2,315. | [10-06](10-06-instruction-tuning-sft.md) |
| 24 | 10/08 DPO | Done 2026-11-09 (3/3) | Implicit reward β·log(π/π_ref); loss −log σ(r_w − r_l), ln 2 at step 0. GPT-2 concise > chatty: DPO lr 5e-7 13% → 21–30%, SimPO 53%, SFT on winners 100%. lr 5e-6: loss 0, winner −2.4, loser −100, collapse (0% concise); + SFT term → 99%. Pref accuracy was 100% on every run, so read generations. | [10-08](10-08-dpo.md) |
| 25 | 11/09 Function Calling | Done 2026-11-10 (3/3) | Model proposes JSON; my code validates, runs, returns a `tool` message, loops to max_iters. Never raise (orphan tool_call_id). llama3.2: closed-book 0/10, strict 3/10, lenient 5/10 (string years), growth 0/5 (can't chain), vague 0/10 + 3 wrong numbers, 0 retries after errors, cap stopped a never-ready tool at 8. | [11-09](11-09-function-calling.md) |
| 26 | 11/10 Evaluation & Testing | Done 2026-11-13 (3/3) | Fixed categorized suite → paired per-case diffs → bootstrap CI → REGRESSION / IMPROVED / NO_SIGNAL. llama3.2, v2 'only the final figure': subtraction 11 → 7/12, but 30-case gate NO_SIGNAL; 5 seeds at T=0.8 → REGRESSION. Graders vs 60 labels: exact 60, ROUGE-L 24, llama3.2 judge 49 (passed 11/24 wrong numbers); pairwise consistent 6/12. | [11-10](11-10-evaluation.md) |
| 27 | 11/11 Caching, Rate Limiting & Cost | Done 2026-11-14 (3/3) | Bill = input-dominated, so cache the prefix: order prompts least → most volatile. Prefill 6,035 → 83 ms, $8.07 → $1.85 per 1K. Exact key = sha256 of the whole request (user-msg-only key hid the v2 regression: 29/30, 0 calls). Semantic cache needs a scope: near-misses (0.88–0.96) beat paraphrases (0.80–0.95); scope → 12/12 right, 0/36 wrong. Runaway hour $57.80 → $4.40 with bucket + breaker. Bill → 4.5%. | [11-11](11-11-caching-cost.md) |
| 28 | 11/12 Guardrails, Safety & Content Filtering | Done 2026-11-23 (3/3) | Two trust boundaries (user, documents). Sandwich: length → injection regex (normalized + base64) → drop poisoned chunks → spotlight + canary → URL allowlist → PII redaction. My regex 21/40 attacks, 3/40 FP; lesson keyword reference 12/40, **19/40 FP**. llama3.2 poisoned 10-Ks: naive 6/12 → prompted 4/12 → guarded 2/12; the fake "$9.9B correction" beat every layer (data poisoning → provenance). | [11-12](11-12-guardrails.md) |
| 29 | 11/13 Building a Production LLM Application | Done 2026-11-27 (3/3) | Cheap-first pipeline built from my 11/11 + 11/12 code: rate limit → injection → sha256 A/B → cache → RAG (skippable) → retry (backoff + jitter + Retry-After + deadline) → fallback chain → cost → redact then URL check → cache write; one JSON log line per request. llama3.2 stream: per-chunk redaction leaked **18/18**, sentence buffer 0 (TTFT 87 → 309 ms, whole reply 1582). Faults: fail 29.2% → 6.0% (retry) → 0% (fallback), p95 1500 → **8101 ms**. Herd: jitter 63 → 30.8 s, 5500 → 2994 requests. | [11-13](11-13-production-app.md) |
| 30 | 11/14 Model Context Protocol | Done 2026-12-02 (2/2) | Stateless MCP: `_meta` (version + capabilities) on every request, `server/discover`, -32602 malformed vs -32022 unsupported version. Protocol errors vs `isError` tool errors. Destructive tools → `input_required` + HMAC(tool, args) `requestState`, host asks the human. stdio = one JSON per line, logs on stderr. llama3.2 via my `run_loop` over stdio: round trip **0.21 ms**; 5 → 50 tools = 495 → 2,791 tokens (~51/tool), cold prefill 7.4 s; shuffled tools 2,696 ms vs 27 ms cached. Poisoned MD&A: llama3.2 0/12 (can't chain), obedient model deleted it; my gate stopped it. | [11-14](11-14-mcp.md) |
| 31 | 11/15 Prompt Caching | Done 2026-12-06 (4/5) | Prefix match: the first changed token ends the cache, so order least → most volatile. Write 1.25× (5m) / 2× (1h), read 0.05× (Sonnet/Opus 5.5); pays back on the 2nd request. My cache model matched Ollama 15/15: timestamp at top ~16 s every request and **$153.78/day** (worse than no cache, $123.48); timestamp at the end **108 ms, $8.64/day**; shuffled chunks miss and pass the lint. `set()` order differs per process → `sorted`. | [11-15](11-15-prompt-caching.md) |
| 32 | 11/16 Agent State Machines | Done 2026-12-08 (5/5) | Agent = graph: nodes return partial updates, reducers merge (`add_messages` appends; no reducer → **1** message), a checkpoint after every step under a `thread_id`. My runtime matched LangGraph on 14 scenarios (LangGraph: +`__start__` checkpoint). `interrupt_before` a risky node + resume from **another process** via a JSON checkpointer; double approve = no-op; un-iterated `stream()` runs nothing. After a deny llama3.2 said **"has been restarted"** with 0 restarts. | [11-16](11-16-agent-state-machines.md) |
| 33 | 11/17 Agent Framework Tradeoffs | Done 2026-12-09 (5/5) | Same loop, different costume: graph (LangGraph), org chart (CrewAI), chat (AutoGen), one agent box (Agno), or plain Python for ≤ 2 calls. Hard needs (resume, human interrupt, fan-out) beat shape. Who branches is the real choice: llama3.2 as manager vs my Python router on 24 SRE conversations = **16/24**, **0/12** approval bypasses but **0/6** END (re-asks after a done/denied restart), **162 tokens / 297 ms** vs 3 µs, **$10.87/day** routing on Sonnet 5.5. | [11-17](11-17-agent-framework-tradeoffs.md) |
| 34 | 19/64 Chunking Strategies, Compared | Done 2026-12-17 (1/1) | Five chunkers with exact offsets, compared on my 30-question SEC golden set (BGE-small, per filing). Structural (one chunk per Item, 16K chars) got recall@5 **1.00** but **0.13** within a 2,500-char budget; the four small strategies tied on r@5 (0.50-0.53, Wilson [0.36, 0.70]), so D-004 = recursive 500 on within-10k (**0.80**) and clean boundaries. Table questions weakest (0.20-0.30). `TENK_HEADING` = `(?i)` + `[^\|\n]*` skips TOC rows. | [19-64](19-64-chunking.md) |
| 35 | 19/65 Hybrid Retrieval (BM25 + Dense) | Done 2026-12-19 (1/1) | BM25 (inverted index) + dense fused with weighted RRF in sec-filings-rag. RRF rewards agreement (1/63+1/62 beats 1/61), so it helps only when retrievers are comparable and miss different questions: BM25 tied dense 0.50 (+4/-4), hybrid **0.57** (+4/-2, p=0.69), tables 0.30 -> **0.50**. Recursive 1500's r@5 0.73 = more characters; at equal 2.5k budget worst (0.47). n=30 can't separate 1-3 Q gaps (~155 needed). | [19-65](19-65-hybrid-retrieval.md) |
| 36 | 19/66 Cross-Encoder Reranker | Done 2026-12-20 (2/2) | MiniLM cross-encoder reranks hybrid top N in sec-filings-rag. Reranked recall@K <= stage-1 recall@N. r@5 0.57 -> **0.67** (+4/-1, p=0.38); ceiling rose 0.73 -> **0.97** with N=100 but r@5 stayed flat: the reranker is the bottleneck (MS MARCO = web prose, misses are table rows). D-008: N=20, K=5, 49 ms. Semantic chunking keeps tables whole (table 0.80) but costs budget (b2.5k 0.57). | [19-66](19-66-reranker.md) |
| 37 | 19/67 Query Rewriting (HyDE, Multi-Query, Decomposition) | Done 2026-12-20 (2/2) | Rewrite before retrieval in sec-filings-rag (llama3.2, cached). HyDE passage goes to dense only (invented rare tokens mislead BM25); rerank against the original question. None beat plain retrieval beyond noise: 10-K-style statements +2/-0 (p=0.5), true paraphrases +0, HyDE ceiling 0.77 -> 0.83 but r@5 0.63, decomposition -3 (over-split, lost context, answered). 9 fused lists = no gain. D-009: off (~1.9 s/query). | [19-67](19-67-query-rewriting.md) |
| 38 | 19/68 RAG Evaluation (precision, recall, MRR, nDCG, faithfulness) | Done 2026-12-22 (1/1) | In sec-filings-rag: my 'recall@5' was a hit rate on the first fact. Added evidence groups (also_needs), ev-rec/P/MRR/nDCG; golden set 150 split 100 dev / 50 test. Dev: +rerank ev-rec 0.69, MRR 0.57, nDCG 0.54; multi-hop reranker gain +0.20 by hit is +0.03 by ev-rec (swaps); only 3/15 multi-hop get both facts; P capped at 0.34; tables are 17/26 misses. D-010 ev-rec headline; D-009 decomposition re-test due. | [19-68](19-68-rag-eval.md) |

## How it all connects

```mermaid
flowchart LR
    A["01/14 Distances<br/>cosine similarity"] --> R["RAG retrieval"]
    B["01/10 PCA<br/>embedding geometry"] --> R
    C["01/06 Softmax and temperature"] --> G["LLM generation"]
    D["01/09 Cross-entropy and perplexity"] --> T["LLM training and eval"]
    C --> D
    E["02/09 Precision / recall / thresholds"] --> V["Evals: guardrails, judges, retrieval@k"]
    F["02/17 Imbalanced data"] --> V
    E --> F
    H["03/03 Backprop<br/>chain rule, vanishing gradients"] --> T
    I["03/05 Loss functions<br/>CE, label smoothing, InfoNCE"] --> T
    I --> R
    J["05/19 Tokenization<br/>BPE, cost, context budget"] --> G
    J --> R
    K["05/22 Embedding models<br/>dense, sparse, RRF, MRR"] --> R
    L["05/23 Chunking<br/>recursive, parent-child, cost"] --> R
    M["07/02 Self-attention<br/>QKV, √d_k, causal mask"] --> G
    M --> T
    N["07/07 GPT<br/>shift-by-one, decoding"] --> G
    N --> T
    M --> N
    O["07/12 KV cache and Flash<br/>prefill/decode, prefix caching"] --> G
    N --> O
    P["11/01 Prompt engineering<br/>spec, test suite, JSON mode"] --> G
    P --> V
    O --> P
    Q["11/02 Few-shot, CoT, self-consistency<br/>reasoning tokens, voting, routing"] --> G
    P --> Q
    N --> Q
    S["11/03 Structured outputs<br/>schema, token masking, retry"] --> G
    P --> S
    N --> S
    U["11/04 Vector search<br/>binary + rescore, IVF, recall vs exact"] --> R
    A --> U
    E --> U
    W["11/05 Context engineering<br/>budget, order, history, truncation"] --> G
    U --> W
    J --> W
    O --> W
    X["11/06 RAG<br/>index + query, 2x2 buckets, chunk headers"] --> R
    X --> G
    U --> X
    W --> X
    Y["11/07 Advanced RAG<br/>BM25, RRF, cross-encoder rerank"] --> R
    X --> Y
    U --> Y
    Z["11/08 LoRA / QLoRA<br/>low-rank adapters, merge, NF4"] --> G
    H --> Z
    M --> Z
    D --> Z
    AA["10/06 SFT<br/>chat template, masked loss, stop token"] --> G
    N --> AA
    D --> AA
    AA --> Z
    AB["10/08 DPO<br/>implicit reward, beta, reference model"] --> G
    AA --> AB
    D --> AB
    Z --> AB
    AC["11/09 Function calling<br/>tool loop, validation, max_iters"] --> G
    S --> AC
    P --> AC
    W --> AC
    AD["11/10 Evals<br/>paired gate, bootstrap/Wilson CI, judge calibration"] --> V
    E --> AD
    P --> AD
    Q --> AD
    AC --> AD
    AE["11/11 Caching and cost<br/>prefix cache, scoped semantic cache, token bucket"] --> G
    O --> AE
    U --> AE
    AD --> AE
    AF["11/12 Guardrails<br/>injection scan, spotlight, URL allowlist, FP/FN"] --> R
    AF --> G
    AG["11/13 Production app<br/>retry+jitter, fallback, guarded stream, p95 logs"] --> G
    AE --> AG
    AF --> AG
    AD --> AG
    E --> AF
    AC --> AF
    AH["11/14 MCP<br/>stateless server, stdio, approval gate, tool-list cost"] --> G
    AC --> AH
    AE --> AH
    AF --> AH
    AI["11/15 Prompt caching<br/>breakpoints, TTL, write/read price, prefix diff"] --> G
    O --> AI
    AE --> AI
    W --> AI
    AH --> AI
    AJ["11/16 Agent state machines<br/>reducers, checkpoints, interrupt, resume, fork"] --> G
    AC --> AJ
    AH --> AJ
    AF --> AJ
    AK["11/17 Framework tradeoffs<br/>shape, who branches, explicit vs LLM routing"] --> G
    AJ --> AK
    AC --> AK
```

- **Cosine similarity** is how a vector database picks the "relevant" chunks.
- **PCA and high-dimensional geometry** explain embedding compression and why distances get less useful as the number of dimensions grows.
- **Softmax and temperature** are how an LLM chooses its next token.
- **Cross-entropy and perplexity** are what an LLM is trained on and evaluated with.
- **Precision, recall and thresholds** are how I'll score guardrails, LLM judges and retrieval.
- **Imbalanced-data techniques** matter because the things worth catching (attacks, hallucinations, fraud) are rare.
