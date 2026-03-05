#!/usr/bin/env python3
"""
svd_simple.py

SVD-based embeddings from a preprocessed Brown corpus.
Steps:
  1) Build sparse co-occurrence matrix (distance-weighted or variable window)
  2) Convert counts -> PPMI
  3) Truncated SVD -> embeddings (U * sqrt(S))
Saves:
  - embeddings/svd.pt   (torch tensor float32 of shape [V, D])
  - embeddings/svd_meta.pkl        (word2idx, idx2word)
"""
import pickle
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, lil_matrix
from scipy.sparse.linalg import svds
import torch
import math
import random
import sys

# ---------- Hyperparameters ----------
MAX_WINDOW = 5           # symmetric context window (default)
EMBED_DIM = 100          # embedding dimensionality
VARIABLE_WINDOW = False  # if True, sample window size per token uniformly from 1..MAX_WINDOW
DIST_WEIGHT = True       # if True, weight each context contribution by 1/d
MIN_FREQ_USED = True     # preprocessing already applied; left as doc flag
SEED = 42

random.seed(SEED)
np.random.seed(SEED)


# ---------- Utility: load preprocessed data (expected from your pipeline) ----------
def load_preprocessed(path='preprocessed.pkl'):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    sentences = data['sentences']   # list[list[str]] (tokens already filtered/cleaned)
    word2idx = data['word2idx']     # dict token -> index
    idx2word = data['idx2word']     # dict index -> token
    return sentences, word2idx, idx2word


# ---------- Step 1: Build sparse co-occurrence (lil accumulation for simplicity) ----------
def build_cooccurrence(sentences, word2idx, max_window=MAX_WINDOW,
                       variable_window=VARIABLE_WINDOW, dist_weight=DIST_WEIGHT,
                       progress_step=10000):
    V = len(word2idx)
    mat = lil_matrix((V, V), dtype=np.float64)

    total = len(sentences)
    for n, sent in enumerate(sentences):
        if n % progress_step == 0:
            print(f"  Building cooccurrence: sentence {n}/{total}", flush=True)
        # convert sentence tokens to indices (should already be in vocab)
        inds = [word2idx[w] for w in sent]

        for i, wi in enumerate(inds):
            # choose a window size for this token
            if variable_window:
                wsize = random.randint(1, max_window)
            else:
                wsize = max_window

            # look right side only, we'll add symmetric entries
            end = min(len(inds), i + wsize + 1)
            for j in range(i+1, end):
                wj = inds[j]
                d = j - i
                weight = 1.0
                if dist_weight:
                    # closer words count more
                    weight = 1.0 / d
                # symmetric increment
                mat[wi, wj] += weight
                mat[wj, wi] += weight

    # convert to CSR for efficient arithmetic and storage
    return mat.tocsr()


# ---------- Step 2: Convert counts -> PPMI (sparse) ----------
def compute_ppmi(sparse_cooc):
    """
    Input: CSR cooccurrence matrix (counts or weighted counts)
    Output: CSR PPMI matrix
    Formula:
        pmi(w,c) = log2( (count(w,c) * total) / (row_sum[w] * col_sum[c]) )
        ppmi = max(pmi, 0)
    We operate only on nonzero entries.
    """
    print("  Computing PPMI...", flush=True)
    total = sparse_cooc.sum()
    row_sums = np.array(sparse_cooc.sum(axis=1)).flatten()
    col_sums = np.array(sparse_cooc.sum(axis=0)).flatten()

    coo = sparse_cooc.tocoo()
    rows = coo.row
    cols = coo.col
    vals = coo.data.astype(np.float64)

    # Avoid division issues: expected = row_sums[rows] * col_sums[cols]
    expected = row_sums[rows] * col_sums[cols]

    # compute PMI; handle zeros safely using numpy errstate
    with np.errstate(divide='ignore', invalid='ignore'):
        pmi_vals = np.log2((vals * total) / expected)
    # replace -inf/NaN with large negative so clamp to zero
    pmi_vals = np.where(np.isfinite(pmi_vals), pmi_vals, -999.0)
    pmi_vals = np.maximum(pmi_vals, 0.0)

    ppmi_mat = coo_matrix((pmi_vals, (rows, cols)), shape=sparse_cooc.shape, dtype=np.float64)
    return ppmi_mat.tocsr()


# ---------- Step 3: Truncated SVD and construct embeddings ----------
def svd_embeddings(ppmi_csr, dim=EMBED_DIM):
    print(f"  Running truncated SVD k={dim} ...", flush=True)
    # svds returns U (V x k), s (k,), Vt (k x V) but with s sorted ascending
    U, s, Vt = svds(ppmi_csr.astype(np.float64), k=dim)
    # sort descending
    order = np.argsort(-s)
    U = U[:, order]
    s = s[order]
    # produce embeddings U * sqrt(S)
    embeddings = U * np.sqrt(s)[np.newaxis, :]
    return embeddings, s


# ---------- Nearest neighbours for quick sanity ----------
def nearest_neighbors(word, embeddings, word2idx, idx2word, k=10):
    if word not in word2idx:
        print(f"  '{word}' not in vocabulary.")
        return
    idx = word2idx[word]
    vec = embeddings[idx]
    norms = np.linalg.norm(embeddings, axis=1)
    norms = np.maximum(norms, 1e-12)
    sims = embeddings.dot(vec) / (norms * np.linalg.norm(vec) + 1e-12)
    top = np.argsort(-sims)[1:k+1]  # skip self
    print(f"Nearest to '{word}':")
    for i in top:
        print(f"  {idx2word[i]:20s} {sims[i]:.4f}")


# ---------- Main ----------
def main(prep_path='preprocessed.pkl'):
    print("Loading preprocessed data...", flush=True)
    sentences, word2idx, idx2word = load_preprocessed(prep_path)
    V = len(word2idx)
    print(f"Vocab: {V}, Sentences: {len(sentences)}", flush=True)

    print("\n[1/3] Build co-occurrence matrix", flush=True)
    cooc = build_cooccurrence(sentences, word2idx,
                              max_window=MAX_WINDOW,
                              variable_window=VARIABLE_WINDOW,
                              dist_weight=DIST_WEIGHT)
    nnz = cooc.nnz
    density = nnz / (V*V) * 100.0
    print(f"  Non-zeros: {nnz:,} ({density:.3f}% dense)\n", flush=True)

    print("[2/3] PPMI transform", flush=True)
    ppmi_mat = compute_ppmi(cooc)
    print(f"  PPMI non-zeros: {ppmi_mat.nnz:,}\n", flush=True)

    print("[3/3] SVD -> embeddings", flush=True)
    emb, svals = svd_embeddings(ppmi_mat, dim=EMBED_DIM)
    print(f"  Embedding shape: {emb.shape}", flush=True)
    print(f"  Top 5 singular values: {svals[:5]}", flush=True)

    # save embeddings and metadata
    import os
    os.makedirs('embeddings', exist_ok=True)
    torch.save(torch.tensor(emb, dtype=torch.float32), 'embeddings/svd.pt')
    with open('embeddings/svd_meta.pkl', 'wb') as f:
        pickle.dump({'word2idx': word2idx, 'idx2word': idx2word}, f)
    print("\nSaved embeddings/svd.pt and svd_meta.pkl\n", flush=True)

    # quick checks
    sample_words = ['king', 'man', 'woman', 'city', 'good', 'money', 'science']
    for w in sample_words:
        nearest_neighbors(w, emb, word2idx, idx2word, k=5)


if __name__ == '__main__':
    prep = 'preprocessed.pkl'
    if len(sys.argv) > 1:
        prep = sys.argv[1]
    main(prep)
