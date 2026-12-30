# ATOM Tokenizer: Technical Research Report & Architecture Proposal

## 1. Executive Summary

Tokenization defines the discrete representational interface between raw text and neural language models. While **Byte Pair Encoding (BPE)** (Sennrich et al., 2016) and **Byte-Level BPE** (Radford et al., 2019) dominate modern LLM pipelines, their greedy, merge-order-dependent encoding is not optimal under either information-theoretic or minimum-token-count objectives. Conversely, recent research on **Minimum-Piece Segmentation** (e.g., PathPiece, Schmidt et al., EMNLP 2024; `sanderland/ctok`) demonstrates that framing segmentation as shortest-path optimization over a vocabulary yields strictly shorter sequences, while also revealing that raw compression alone does not guarantee superior downstream language modeling.

**ATOM** (*Trie-Accelerated Minimum-cost* Tokenizer) is an independent, research-grade tokenizer architecture designed to investigate and unify:
1. **Minimum-cost dynamic programming segmentation** over a prefix trie ($L(x) = \min \sum_i \text{cost}(t_i)$).
2. **Two genuinely distinct vocabulary learning algorithms** operating under identical corpus and vocabulary budgets:
   - **Unigram-MDL (`unigram_mdl`)**: Top-down Expectation-Maximization + Minimum Description Length pruning with probabilistic costs $\text{cost}(t_i) = -\log P(t_i)$.
   - **PMI-MinPiece (`pmi_minpiece`)**: Bottom-up Pointwise Mutual Information & frequency-guided piece discovery paired with uniform or frequency-weighted minimum-piece segmentation.
3. **Lossless UTF-8 byte fallback**, deterministic tie-breaking, optional Forward-Backward subword regularization, and a rigorous evaluation harness comparing ATOM against Hugging Face BPE, SentencePiece BPE, and SentencePiece Unigram—including end-to-end small Transformer language model training.

---

## 2. Comparative Analysis of Tokenizer Architectures

| Paradigm | Vocabulary Construction | Inference / Segmentation | Fallback | Regularization | Key Strengths | Key Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BPE** (Sennrich et al., 2016) | Bottom-up greedy pair merging by corpus frequency | Replay merge rank order greedily | `<unk>` or char | BPE-dropout | Simple, fast training, strong baseline | Merge-order lock-in; suboptimal segmentations; frequency-biased |
| **Byte-Level BPE** (GPT-2) | BPE over UTF-8 bytes (256 base) | Greedy merge replay over bytes | Inherent (256 bytes) | BPE-dropout | Zero `<unk>`, universal Unicode | Multi-byte UTF-8 chars can split mid-codepoint; long sequences for non-Latin scripts |
| **WordPiece** (Schuster & Nakajima, 2012) | Bottom-up pair merging by likelihood / PMI score | Greedy longest-match-first (MaxMatch) | `<unk>` | None | Better morphological splits than raw frequency BPE | Greedy left-to-right MaxMatch can hit dead ends or suboptimal splits |
| **Unigram LM** (Kudo, 2018) | Top-down EM + likelihood-loss pruning from seed vocab | Viterbi DP maximizing $\prod P(t_i)$ | Char / byte fallback | Forward-Backward sampling | Principled probabilistic objective; native subword regularization | Sensitive to seed vocabulary quality; slower EM training |
| **SentencePiece** (Kudo & Richardson, 2018) | Supports both Unigram & BPE on raw Unicode stream | Viterbi (Unigram) or merge replay (BPE) | Byte fallback (`<0xXX>`) | Subword sampling | Language-agnostic (whitespace as `▁`), lossless round-trip | Cross-word merges if pre-tokenization is disabled |
| **Minimum-Piece / PathPiece** (Schmidt et al., 2024; `ctok`) | Decoupled (e.g., BPE-init or measured vocab) | Shortest-path DP minimizing $\sum 1$ (token count) | Byte / char fallback | Tie-breaking rules | Theoretical minimum token count for a fixed vocab | Compression ≠ LM quality; requires careful pre-tokenization |
| **ATOM (Proposed)** | Dual: `unigram_mdl` (top-down EM+MDL) & `pmi_minpiece` (bottom-up PMI) | Prefix-Trie DP minimizing $\sum \text{cost}(t_i)$ | UTF-8 byte fallback (`<0x00>`..`<0xFF>`) | Forward-Backward lattice sampling | Unifies min-piece and probabilistic objectives; extensible; lossless | DP inference is $O(N \cdot L_{\max})$ vs $O(N)$ greedy |

---

## 3. Tokenization and Downstream Language Model Behavior

### 3.1 Training Efficiency, Sequence Length, and Vocabulary Size
- **Compute & Context**: Attention scales as $O(T^2)$ in sequence length $T$. Reducing tokens per byte directly increases effective context window capacity and reduces FLOPs per document.
- **Parameter Budget**: Embedding and LM-head matrices scale as $O(V \cdot d_{\text{model}})$. Larger vocabularies $V$ shorten $T$ but increase memory footprint, softmax latency, and risk under-training rare token embeddings in smaller models.

### 3.2 Multilingual Representation & Fertility Parity
Byte-level tokenizers trained predominantly on English assign multi-byte UTF-8 sequences (2–4 bytes per character in Arabic, CJK, Devanagari, Cyrillic) to multiple tokens if subwords are not learned, creating severe **fertility disparities** (tokens/character) across languages. Including Unicode-aware pre-tokenization and sufficient multilingual seed coverage mitigates this, while UTF-8 byte fallback guarantees zero `<unk>` tokens on unseen scripts.

### 3.3 Rare Words, Morphology, Numbers, and Source Code
- **Morphology**: Greedy BPE often merges high-frequency stem+suffix fragments arbitrarily, whereas probabilistic/MDL objectives (`unigram_mdl`) and PMI-based selection (`pmi_minpiece`) better preserve reusable morphemes.
- **Numbers & Math**: Arbitrary multi-digit merges (e.g., `199` + `8` vs `19` + `98`) hurt arithmetic generalization. Grouping digits into bounded chunks (e.g., 1–3 digits, or single digits) during pre-tokenization provides consistent numerical structure.
- **Source Code**: Indentation (repeated spaces/tabs), operators, and identifiers (`snake_case`, `camelCase`) benefit from preserving whitespace runs as dedicated tokens and avoiding merges across punctuation/identifier boundaries.

### 3.4 Compression vs. Downstream Quality
Schmidt et al. (2024, *"Tokenization Is More Than Compression"*) showed across 64 LMs (350M–2.4B) that minimizing token count alone (PathPiece) does not automatically outperform BPE or Unigram. Pre-tokenization boundaries, piece frequency distribution (avoiding ultra-rare long pieces), and consistent morphological structure are critical. ATOM explicitly tests both **minimum-piece** ($\text{cost}=1$) and **probabilistic minimum-cost** ($\text{cost}=-\log P(t)$) objectives on identical corpora and downstream LM tasks.

---

## 4. ATOM Architecture Design

### 4.1 Pipeline Overview
```
Raw Text ─▶ Normalization (NFC/NFKC/NFD/NFKD/none) ─▶ Pre-Tokenization (Regex / Boundary / Raw)
   ─▶ UTF-8 Byte Conversion ─▶ Prefix-Trie DP Segmentation ─▶ Token IDs
```
Decoding maps token IDs back to UTF-8 byte sequences, concatenates them, and decodes UTF-8 with `errors="replace"` only if corrupted, guaranteeing **exact lossless round-tripping** for all valid Unicode strings.

### 4.2 Mathematical Formulation of Segmentation
Given an input pre-token byte sequence $x = b_1 b_2 \dots b_N$ and vocabulary $\mathcal{V}$ (which always includes all 256 single-byte fallback tokens $\mathcal{B} \subset \mathcal{V}$), a valid segmentation is a sequence of pieces $S = (t_1, \dots, t_k)$ with $t_i \in \mathcal{V}$ such that $t_1 \circ \dots \circ t_k = x$.

The **Minimum-Cost Segmentation** objective is:
$$L(x) = \min_{S:\, \text{concat}(S) = x} \sum_{i=1}^{k} \text{cost}(t_i)$$

- **Probabilistic Cost Mode** (`objective="probabilistic"`):
  $\text{cost}(t) = -\log P(t)$, where $P(t)$ is the learned unigram probability. Minimizing $\sum \text{cost}(t_i)$ is equivalent to maximizing $\prod P(t_i)$ (Viterbi decoding).
- **Minimum-Piece Cost Mode** (`objective="min_piece"`):
  $\text{cost}(t) = 1.0$ for learned multi-byte/char pieces, and $\text{cost}(b) = 1.0 + \epsilon_{\text{fallback}}$ for fallback single bytes (so multi-byte UTF-8 characters or learned pieces are preferred over raw fallback bytes when tied).
- **Deterministic Tie-Breaking**: When two segmentations achieve identical minimum cost (within relative floating-point tolerance $10^{-9} \cdot \max(1, |\text{cost}|)$), ATOM breaks ties deterministically on the first piece at each DP position—configurable via `SegmentationConfig.tie_breaking` (`"longest_first"` by default, or `"shortest_first"`).
- **Subword Regularization** (`sample=True`, temperature $T = 1/\alpha > 0$):
  Runs a backward pass computing log-sum-exp partition values $\log \beta_i = \log \sum_{j > i} \exp(-\alpha \cdot \text{cost}(x_{i:j}) + \log \beta_j)$ and samples forward from $0$ to $N$.

### 4.3 Prefix-Trie Dynamic Programming Engine
To avoid $O(N^2)$ substring hashing:
1. All vocabulary byte-pieces are inserted into a compact **Prefix Trie** (`ByteTrie`), storing `(token_id, cost)` at terminal nodes and tracking `max_piece_len`.
2. Backward DP iterates $i = N-1 \dots 0$. At position $i$, it walks the trie byte-by-byte along $x[i : i + L_{\max}]$.
3. Each terminal node reached at $j$ updates `dp[i]` in $O(1)$ amortized time. Total complexity is $O(N \cdot L_{\max})$, which is linear in $N$ for bounded $L_{\max}$.

### 4.4 Vocabulary Learning Algorithms

#### Algorithm 1: `unigram_mdl` (Top-Down EM + MDL Pruning)
1. **Pre-tokenize** corpus into counted chunks `(bytes_chunk, count)`.
2. **Seed Vocabulary**: Mine frequent substrings up to `max_piece_length` (default 16 bytes) using a bounded frequency/suffix counter, keeping top `seed_vocab_size` (e.g., $4\times$ target `vocab_size`) plus all 256 base bytes.
3. **EM Loop**:
   - *E-step*: Run Viterbi DP (`_viterbi_segment_counts` / `ntrie.viterbi_counts`) over unique pre-tokens weighted by corpus count to accumulate piece counts $E[t]$.
   - *M-step*: Update $P(t) = (E[t] + \alpha_{\text{smooth}}) / \sum_{t'} (E[t'] + \alpha_{\text{smooth}})$.
4. **MDL Pruning**:
   - For each non-base piece $t$, estimate the corpus log-likelihood loss $\Delta \mathcal{L}(t)$ if $t$ were removed and replaced by its best alternative segmentation, minus a description-length penalty $\lambda \cdot |t|$.
   - Prune the bottom `prune_fraction` (e.g., 20%) of pieces with smallest $\Delta \mathcal{L}(t)$ until $|\mathcal{V}| \le V_{\text{target}}$.
5. Run final EM iterations to calibrate $\text{cost}(t) = -\log P(t)$.

#### Algorithm 2: `pmi_minpiece` (Bottom-Up PMI + Minimum-Piece Selection)
1. **Pre-tokenize** corpus into counted chunks `(bytes_chunk, count)`.
2. **Initialize** vocabulary with all 256 base bytes (plus observed single characters).
3. **Iterative PMI-Weighted Discovery**:
   - In each round, scan current optimal segmentations of weighted chunks and count adjacent piece bigrams $(t_a, t_b)$.
   - Score candidate merges by a **Pointwise Mutual Information + Frequency** objective:
     $$\text{score}(t_a, t_b) = f(t_a, t_b) \cdot \max\left(0, \log \frac{P(t_a, t_b)}{P(t_a)P(t_b)}\right)^\beta$$
     (with configurable $\beta \in [0, 1]$ interpolating between pure frequency and PMI).
   - Select top-$K$ non-overlapping candidates per round (batch merging for speed and diversity), add $t_a \circ t_b$ to $\mathcal{V}$, and re-segment.
4. **Cost Assignment**:
   - Stop adding merges once $|\mathcal{V}| = V_{\text{target}}$ (or no candidate meets `min_frequency`).
   - Run exact DP over the corpus to assign either uniform `min_piece` costs ($\text{cost}(t) = 1.0$) or empirical probabilistic costs ($\text{cost}(t) = -\log P(t)$).

### 4.5 Repository Structure
```
atom-tokenizer/
├── pyproject.toml
├── setup.py
├── MANIFEST.in
├── README.md
├── native/
│   └── atom_dp.c              # Compact C11 sorted-edge trie + batch DP kernel
├── docs/
│   ├── index.html
│   └── research_and_architecture.md
├── src/atom_tokenizer/
│   ├── __init__.py
│   ├── config.py              # Explicit configuration dataclasses
│   ├── normalization.py       # Unicode normalization & pre-tokenization
│   ├── data.py                # Plain text, JSONL, streaming, train/eval split
│   ├── vocabulary.py          # Vocabulary, special tokens, 256-byte fallback
│   ├── segmentation/
│   │   ├── __init__.py
│   │   ├── trie.py            # Byte-level Prefix Trie
│   │   ├── native.py          # ctypes bindings for atom_dp
│   │   └── engine.py          # DP min-cost, tie-breaking, FFBS sampling
│   ├── algorithms/
│   │   ├── __init__.py
│   │   ├── base.py            # Abstract TrainerAlgorithm interface
│   │   ├── unigram_mdl.py     # Top-down EM + MDL pruning
│   │   └── pmi_minpiece.py    # Bottom-up PMI + min-piece learning
│   ├── trainer.py             # High-level training orchestrator
│   ├── serialization.py       # Deterministic JSON save/load
│   ├── tokenizer.py           # Public Tokenizer API
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py         # Compression, coverage, throughput, memory
│       ├── baselines.py       # HF BPE, SP BPE, SP Unigram wrappers
│       └── lm_eval.py         # Small PyTorch Transformer LM benchmark
├── tests/                     # 20 pytest unit & integration tests
├── benchmarks/                # Throughput & memory benchmarks
├── experiments/               # Reproducible comparison & LM scripts
└── examples/                  # Quickstart & usage examples
```
