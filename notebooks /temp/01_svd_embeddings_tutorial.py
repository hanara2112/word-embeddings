# %% [markdown]
# # Part 1: SVD-Based Word Embeddings — From Theory to Code
#
# ## The Big Picture
#
# ```
# Raw Text → Tokenize → Build Vocab → Co-occurrence Matrix → PPMI Transform → SVD → Embeddings
# ```
#
# **Core idea:** Words that appear in similar *contexts* have similar *meanings*.
# We capture this by counting co-occurrences, then compress the counts into dense vectors.
#
# ### Why does this work?
# - "The **cat** sat on the mat" and "The **dog** sat on the mat" → cat and dog share context
# - If two words share many contexts, their co-occurrence rows will be similar
# - SVD finds the "essence" of these patterns in fewer dimensions

# %% [markdown]
# ## Step 1: Toy Dataset
#
# We'll use a tiny corpus so you can trace every number by hand.
# In the real assignment, you'll use NLTK's Brown Corpus (~1.16M tokens).

# %%
# Our toy corpus — 8 sentences about animals and royalty
corpus = [
    ["the", "king", "sat", "on", "the", "throne"],
    ["the", "queen", "sat", "on", "the", "throne"],
    ["the", "king", "wore", "a", "crown"],
    ["the", "queen", "wore", "a", "crown"],
    ["the", "cat", "sat", "on", "the", "mat"],
    ["the", "dog", "sat", "on", "the", "mat"],
    ["a", "cat", "chased", "a", "dog"],
    ["the", "king", "and", "queen", "ruled"],
]

# Flatten to see all tokens
all_tokens = [w for sent in corpus for w in sent]
print(f"Total tokens: {len(all_tokens)}")
print(f"Unique words: {len(set(all_tokens))}")
print(f"Vocabulary: {sorted(set(all_tokens))}")

# %% [markdown]
# ## Step 2: Build Vocabulary
#
# **Why?** We need a fixed mapping: word → integer index.
# In the assignment, you'll also apply `min_count` filtering to remove rare words.
#
# For our toy example, we keep everything.

# %%
from collections import Counter

word_counts = Counter(all_tokens)
print("Word frequencies:")
for w, c in word_counts.most_common():
    print(f"  {w}: {c}")

# Build word <-> index mappings
# Sort for reproducibility
vocab = sorted(word_counts.keys())
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for w, i in word2idx.items()}
V = len(vocab)
print(f"\nVocab size V = {V}")
print(f"word2idx: {word2idx}")

# %% [markdown]
# ## Step 3: Co-occurrence Matrix
#
# ### What is it?
# A V×V matrix where entry (i, j) = "how many times word_i appears near word_j"
#
# ### The window parameter
# With window=2, for the sentence `[the, king, sat, on, the, throne]`:
# - Context of "king" (position 1): words at positions {0, 2, 3} = {the, sat, on}
# - Context of "sat" (position 2): words at positions {0, 1, 3, 4} = {the, king, on, the}
#
# **Why window=2?** Smaller windows → syntactic similarity. Larger → topical similarity.
#
# ### Mathematical definition
# $$\text{CoOccur}(w, c) = \sum_{\text{sentences}} \sum_{i: \text{token}_i = w} \sum_{\substack{j: |i-j| \leq L \\ j \neq i}} \mathbb{1}[\text{token}_j = c]$$

# %%
import numpy as np

WINDOW = 2  # Context window size

# Initialize co-occurrence matrix with zeros
cooccur = np.zeros((V, V), dtype=np.float64)

# Count co-occurrences
for sentence in corpus:
    for i, word in enumerate(sentence):
        w_idx = word2idx[word]
        # Look at neighbors within the window
        for j in range(max(0, i - WINDOW), min(len(sentence), i + WINDOW + 1)):
            if i == j:
                continue  # Skip the word itself
            c_idx = word2idx[sentence[j]]
            cooccur[w_idx, c_idx] += 1

# Let's visualize it
print("Co-occurrence matrix:")
print(f"{'':>10}", end="")
for w in vocab:
    print(f"{w:>8}", end="")
print()
for i, w in enumerate(vocab):
    print(f"{w:>10}", end="")
    for j in range(V):
        print(f"{cooccur[i,j]:>8.0f}", end="")
    print()

# %% [markdown]
# ### 🔍 Interpret the matrix above
#
# Notice:
# - **"king" and "queen"** share high co-occurrence with "the", "sat", "wore", "crown"
# - **"cat" and "dog"** share high co-occurrence with "the", "sat", "on", "mat"
# - The matrix is **symmetric**: cooccur(king, sat) == cooccur(sat, king)
# - **"the"** co-occurs with everything → it's not informative!
#
# This is the problem: raw counts are dominated by frequent words. We need PPMI.

# %% [markdown]
# ## Step 4: PPMI (Positive Pointwise Mutual Information)
#
# ### The problem with raw counts
# "the" appears with everything, so raw co-occurrence says every word is similar to "the".
# We need to ask: *"Does this word pair co-occur MORE than we'd expect by chance?"*
#
# ### PMI formula
# $$\text{PMI}(w, c) = \log_2 \frac{P(w, c)}{P(w) \cdot P(c)}$$
#
# - $P(w, c) = \frac{\text{CoOccur}(w,c)}{\sum_{w',c'} \text{CoOccur}(w',c')}$ — joint probability
# - $P(w) = \frac{\sum_c \text{CoOccur}(w,c)}{\sum_{w',c'} \text{CoOccur}(w',c')}$ — marginal
#
# **Intuition:** PMI is high when two words co-occur *surprisingly often* relative to their individual frequencies.
#
# ### Why "Positive"?
# Negative PMI means "co-occurs less than expected" — but this is unreliable with sparse data.
# So we clip: $\text{PPMI}(w,c) = \max(0, \text{PMI}(w,c))$

# %%
# Compute PPMI
total = cooccur.sum()
row_sums = cooccur.sum(axis=1)  # P(w) * total
col_sums = cooccur.sum(axis=0)  # P(c) * total

ppmi = np.zeros_like(cooccur)

for i in range(V):
    for j in range(V):
        if cooccur[i, j] == 0:
            continue
        # PMI = log2( P(w,c) / (P(w) * P(c)) )
        #     = log2( cooccur[i,j] * total / (row_sums[i] * col_sums[j]) )
        pmi = np.log2(cooccur[i, j] * total / (row_sums[i] * col_sums[j]))
        ppmi[i, j] = max(0, pmi)  # Clip negatives

print("PPMI matrix:")
print(f"{'':>10}", end="")
for w in vocab:
    print(f"{w:>8}", end="")
print()
for i, w in enumerate(vocab):
    print(f"{w:>10}", end="")
    for j in range(V):
        print(f"{ppmi[i,j]:>8.2f}", end="")
    print()

# %% [markdown]
# ### 🔍 Interpret the PPMI matrix
#
# Compare with raw counts:
# - **"the"** now has LOW PPMI with most words — its high frequency is "expected", not surprising
# - **"king" ↔ "throne"** has HIGH PPMI — they co-occur more than chance predicts
# - **"cat" ↔ "chased"** has HIGH PPMI — rare but meaningful co-occurrence
#
# PPMI has removed the frequency bias! Now we can compress this into embeddings.

# %% [markdown]
# ## Step 5: SVD (Singular Value Decomposition)
#
# ### What is SVD?
# Any matrix M can be decomposed as: $M = U \Sigma V^T$
# - $U$ (V × k): left singular vectors → **our word embeddings!**
# - $\Sigma$ (k × k): diagonal matrix of singular values (importance weights)
# - $V^T$ (k × V): right singular vectors (context embeddings)
#
# ### Why SVD?
# The PPMI matrix is V×V (10k × 10k in the assignment). That's too large to use directly.
# SVD finds the **best rank-k approximation** — it keeps the most important patterns
# and discards noise. This is dimensionality reduction.
#
# ### Which embeddings to use?
# We use $U \cdot \sqrt{\Sigma}$ — scaling by sqrt of singular values preserves magnitude
# information and empirically works better than raw U.
#
# ### Assignment note
# For the real assignment, use `scipy.sparse.linalg.svds` or `sklearn.decomposition.TruncatedSVD`
# since the PPMI matrix will be sparse. Here we use numpy for transparency.

# %%
EMBED_DIM = 3  # Tiny dim for visualization (use 100 in assignment)

# Full SVD
U, S, Vt = np.linalg.svd(ppmi, full_matrices=False)

# Truncate to EMBED_DIM dimensions
U_k = U[:, :EMBED_DIM]         # (V, k)
S_k = np.diag(S[:EMBED_DIM])   # (k, k)

# Our embeddings: U * sqrt(Sigma)
embeddings = U_k @ np.sqrt(S_k)  # (V, k)

print(f"Embedding shape: {embeddings.shape}  (vocab_size × embed_dim)")
print(f"\nSingular values: {S[:6].round(2)}")
print(f"Top-{EMBED_DIM} capture {S[:EMBED_DIM].sum()/S.sum()*100:.1f}% of total variance")
print(f"\nWord embeddings:")
for i, w in enumerate(vocab):
    print(f"  {w:>10}: {embeddings[i].round(3)}")

# %% [markdown]
# ## Step 6: Evaluate — Nearest Neighbors
#
# The ultimate test: do similar words have similar embeddings?
# We measure similarity using **cosine similarity**: $\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{||\mathbf{a}|| \cdot ||\mathbf{b}||}$

# %%
from numpy.linalg import norm

def cosine_sim(a, b):
    return np.dot(a, b) / (norm(a) * norm(b) + 1e-10)

def nearest_neighbors(query, embeddings, word2idx, idx2word, top_k=3):
    """Find the top_k most similar words to query."""
    q_idx = word2idx[query]
    q_vec = embeddings[q_idx]
    sims = [(idx2word[i], cosine_sim(q_vec, embeddings[i]))
            for i in range(len(embeddings)) if i != q_idx]
    sims.sort(key=lambda x: -x[1])
    return sims[:top_k]

# Test with our toy embeddings
for query in ["king", "cat", "sat"]:
    neighbors = nearest_neighbors(query, embeddings, word2idx, idx2word)
    print(f"Nearest to '{query}':")
    for w, sim in neighbors:
        print(f"  {w:>10}  (cosine = {sim:.3f})")
    print()

# %% [markdown]
# ### 🔍 Interpretation
#
# Even with our **tiny** corpus (8 sentences, 3 dimensions):
# - "king" should be near "queen" (both royal context)
# - "cat" should be near "dog" (both animal context)
# - This validates our pipeline works!
#
# With the Brown Corpus (1M+ tokens, 100 dims), these relationships will be much richer.

# %% [markdown]
# ## Step 7: Save as .pt File
#
# The assignment requires PyTorch `.pt` format. Here's how:

# %%
import torch

svd_data = {
    "embeddings": torch.tensor(embeddings, dtype=torch.float32),
    "word2idx": word2idx,
    "idx2word": idx2word,
}
# torch.save(svd_data, "embeddings/svd_embeddings.pt")  # Uncomment for real use
print(f"Would save: embeddings tensor {svd_data['embeddings'].shape}")
print(f"Contains: {list(svd_data.keys())}")

# %% [markdown]
# ## 📋 Mapping to Assignment
#
# | Toy Example Step | Assignment Equivalent |
# |---|---|
# | 8 hand-typed sentences | `nltk.corpus.brown.sents()` → ~57k sentences |
# | Keep all words | `min_count=5` → filter rare words, map to `<UNK>` |
# | `np.zeros((V,V))` dense matrix | `scipy.sparse.lil_matrix((V,V))` — sparse is essential |
# | `np.linalg.svd()` | `scipy.sparse.linalg.svds(ppmi, k=100)` — truncated, faster |
# | `EMBED_DIM=3` | `EMBED_DIM=100` |
# | `WINDOW=2` | `WINDOW=5` (balanced syntactic/topical) |
# | Print to screen | `torch.save(data, "svd_embeddings.pt")` |

# %%
