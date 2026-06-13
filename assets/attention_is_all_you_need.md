# Core idea from the paper that powers this project

> **"Attention Is All You Need"** — Vaswani et al., NeurIPS 2017
> 📄 [arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)

## One-line summary

The paper proposed the **Transformer** — a sequence model built entirely on an
attention mechanism, with **no recurrence and no convolutions**. It became the
backbone of essentially every modern LLM (GPT, BERT, BGE embeddings, etc.).

## The Scaled Dot-Product Attention (the one formula you need)

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V
$$

- **Q** = queries (what I'm looking for)
- **K** = keys (what each token advertises)
- **V** = values (the actual content to retrieve)
- $d_k$ = key dimensionality, used as a scaling factor so dot products don't blow up

In **multi-head attention**, you run $h$ such attentions in parallel with
different learned projections and concatenate:

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W^O
$$

where $\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$.

## Why it matters for this RAG chatbot

1. **Dense embeddings via self-attention** — `BAAI/bge-m3` is a Transformer
   *encoder*. Each token in your PDF chunk attends to every other token; the
   final [CLS]-style representation is the chunk's 1024-dim embedding.
2. **FAISS similarity = scaled dot-product** — when you ask a question, the
   retriever encodes it as a query vector $q$ and finds chunks with the
   largest $q \cdot k$ (after $\ell_2$ normalization, this is cosine
   similarity). Same math the paper used, just with no learned $W^V$ at
   retrieval time.
3. **Positional encodings** — the paper's sinusoidal positional scheme (and
   its modern rotary / ALiBi successors) is what lets the embedding model
   respect word order inside a chunk.

## Citation

```bibtex
@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and
               Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N and
               Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2017},
}
```
