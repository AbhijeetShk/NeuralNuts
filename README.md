# Neural Networks from Scratch

A from-scratch implementation and exploration of modern neural network and language-modeling systems, progressing from character-level language models to Transformer architectures and GPT tokenization.

The project focuses on understanding the mechanics behind these systems by implementing core components directly in PyTorch, validating them against autograd/reference implementations, and extending them with independent experiments.

## Implemented

### Character-Level Language Models
- Bigram language modeling and autoregressive sampling
- MLP language models with learned character embeddings
- Context-window based prediction
- Hierarchical / progressively structured context modeling
- Training, validation, and test evaluation
- Temperature-controlled generation
- Perplexity and loss analysis

### Optimization & Training Diagnostics
- Activation and gradient statistics
- Dead/saturated neuron diagnostics
- Batch Normalization
- Manual forward/backward derivations
- Manual implementation of:
  - Softmax
  - Cross-entropy
  - BatchNorm gradients
  - Parameter gradients
- Numerical validation of manual gradients against PyTorch autograd
- Train/validation/test evaluation and checkpointing

### Attention & Transformers
- Causal context aggregation
- Self-attention from first principles
- Scaled dot-product attention
- Learned Query / Key / Value projections
- Causal masking
- Attention dropout
- Reusable attention heads
- Multi-head self-attention
- Feed-forward networks
- Residual connections
- Layer normalization
- Positional embeddings
- Transformer blocks
- Autoregressive text generation

### GPT
- Character/byte-level language modeling pipeline
- Configurable datasets and batch loading
- Training and generation scripts
- Checkpoint save/resume
- Synthetic arithmetic reasoning experiments
- Causality tests to verify that future tokens cannot influence earlier positions

### GPT-2

Implementation and experimentation with GPT-2 Small (12 layers, 12 heads, 768 embedding dimensions), covering the model architecture, data pipeline, training infrastructure, and evaluation.

**Architecture & Training**
- GPT-2 transformer implementation: causal self-attention, multi-head attention, MLP blocks, residual connections, and weight tying.
- GPT-2 BPE tokenization with vocabulary padding.
- FineWeb-Edu streaming preparation and memory-mapped, sharded token loading.
- Gradient accumulation, cosine learning-rate scheduling, AdamW, and gradient clipping.
- Versioned checkpoints with optimizer, data-loader, and RNG state restoration.

**Systems & Architectural Trade-offs**
- MPS execution on Apple Silicon, with conditional CUDA support.
- Manual causal attention on MPS; CUDA SDPA path retained after MPS SDPA caused unacceptable stalls during training.
- Conditional AMP, fused optimizer, and compilation support on CUDA.
- Multi-GPU DDP with rank-aware data loading, gradient synchronization, and distributed checkpoint restoration.
- Separate inference and evaluation paths to avoid initializing the training pipeline unnecessarily.

**Evaluation & Experiments**
- Validation loss estimation and full HellaSwag evaluation.
- Autoregressive generation with top-k sampling.
- Qualitative comparison against pretrained GPT-2 Small.
- Distributed training launcher and smoke-test coverage.

**Experiment:** 500 optimizer steps on approximately 10M FineWeb-Edu tokens (Apple M1 / MPS).

**Results:** Training loss: 6.9379 · Validation loss: 6.6549 · HellaSwag: 24.52% (2,462 / 10,042).

**Observations:** Generated text exhibits emerging language patterns but lacks grammatical and semantic consistency compared with pretrained GPT-2. HellaSwag performance remains near chance level.

**Limitations:** Full-scale pretraining and actual multi-GPU execution remain unverified. CUDA-specific paths are implemented but require hardware validation.

### Tokenization & BPE
- Unicode and UTF-8 exploration
- Byte-level text representation
- Byte Pair Encoding implemented from scratch
- Pair-frequency statistics and iterative merging
- Vocabulary construction
- BPE encoding and decoding
- Tokenizer serialization
- Regex-based pre-tokenization
- GPT-2 tokenizer exploration/reimplementation
- GPT-4-style tokenization and `cl100k_base` comparison
- Special-token handling
- Tokenization compression statistics
- Character vs byte vs BPE comparisons
- Multilingual / Unicode round-trip validation
- `tiktoken` compatibility testing
- SentencePiece exploration
- Prompt compression and learned-token concepts
- Multimodal tokenization and vector-quantized representations

## Validation & Experiments

Implementations are tested through:

- Shape and dimensionality checks
- Encode/decode round-trip tests
- Unicode and multilingual inputs
- Causal masking tests
- Numerical gradient checks against PyTorch autograd
- Reference comparisons against established tokenizers
- Compression-ratio measurements
- Temperature-based sampling experiments
- Train/validation/test loss and perplexity
- Synthetic reasoning datasets
- Edge-case and failure-mode exploration
- Language-model benchmark evaluation using HellaSwag
- Qualitative generation comparisons against pretrained GPT-2

## Philosophy

The objective is not to reproduce a framework or hide complexity behind abstractions.

Core mechanisms are rebuilt from first principles, inspected at the tensor level, tested against independent references, and extended beyond the original implementations where useful.

> Understand the mechanism → implement it → validate it → extend it.