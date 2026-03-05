# %% [markdown]
# # Part 2: Word2Vec (Skip-Gram) with Negative Sampling
#
# ## The Big Picture
#
# ```
# Raw Text → Vocab → Training Pairs (center, context) → Neural Net → Negative Sampling Loss → SGD → Embeddings
# ```
#
# **Core idea:** Instead of counting co-occurrences, we *predict* context words from center words.
# The weights learned by the neural network become our word embeddings.
#
# ### SVD vs Word2Vec — What changed?
# | SVD | Word2Vec |
# |-----|----------|
# | Count all co-occurrences globally | Learn from one (center, context) pair at a time |
# | Deterministic (same input → same output) | Stochastic (random init, random negatives) |
# | Matrix factorization | Gradient descent on prediction task |
# | One-shot computation | Iterative training over epochs |
#
# Both methods produce similar quality embeddings. Word2Vec is more flexible and scales better.

# %% [markdown]
# ## Step 1: Same Toy Dataset

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import Counter
import random

random.seed(42)
torch.manual_seed(42)
np.random.seed(42)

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

all_tokens = [w for sent in corpus for w in sent]
word_counts = Counter(all_tokens)
vocab = sorted(word_counts.keys())
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for w, i in word2idx.items()}
V = len(vocab)
print(f"Vocab: {vocab} (size={V})")

# %% [markdown]
# ## Step 2: Generate Training Pairs
#
# ### Skip-Gram idea
# Given a **center** word, predict each **context** word within a window.
#
# For `[the, king, sat, on, the, throne]` with window=2:
# - center="king" → context pairs: (king,the), (king,sat), (king,on)
# - center="sat" → context pairs: (sat,the), (sat,king), (sat,on), (sat,the)
#
# ### Dynamic window (real implementation trick)
# Instead of always using the full window, randomly sample window size from [1, W].
# This makes closer words appear more often → implicitly weights by proximity.
# We skip this in the toy example for simplicity.

# %%
WINDOW = 2

def generate_training_pairs(corpus, window=WINDOW):
    """Generate (center_word_idx, context_word_idx) pairs."""
    pairs = []
    for sentence in corpus:
        indices = [word2idx[w] for w in sentence]
        for i, center in enumerate(indices):
            for j in range(max(0, i - window), min(len(indices), i + window + 1)):
                if i == j:
                    continue
                pairs.append((center, indices[j]))
    return pairs

pairs = generate_training_pairs(corpus)
print(f"Total training pairs: {len(pairs)}")
print(f"\nFirst 10 pairs (as words):")
for center, context in pairs[:10]:
    print(f"  center='{idx2word[center]}' → context='{idx2word[context]}'")

# %% [markdown]
# ## Step 3: Negative Sampling — The Key Innovation
#
# ### The problem with full softmax
# To predict context, naive approach: softmax over entire vocabulary
# $$P(c | w) = \frac{\exp(\mathbf{v}_c \cdot \mathbf{v}_w)}{\sum_{c' \in V} \exp(\mathbf{v}_{c'} \cdot \mathbf{v}_w)}$$
# This requires computing the dot product with **every** word in vocab → O(V) per pair!
#
# ### Negative sampling solution
# Instead of computing the full softmax, reformulate as binary classification:
# - **Positive pair** (king, throne): "Yes, these co-occur" → push dot product UP
# - **Negative pairs** (king, chased), (king, mat): "No, these don't" → push dot product DOWN
#
# ### Loss function
# $$\mathcal{L} = -\log \sigma(\mathbf{v}_c \cdot \mathbf{v}_w) - \sum_{i=1}^{k} \log \sigma(-\mathbf{v}_{n_i} \cdot \mathbf{v}_w)$$
#
# Where $\sigma(x) = \frac{1}{1+e^{-x}}$ is sigmoid, and $n_1, ..., n_k$ are k negative samples.
#
# ### How to sample negatives?
# Sample from **unigram distribution raised to 0.75 power**: $P(w) \propto f(w)^{0.75}$
#
# The 0.75 exponent flattens the distribution → rare words get sampled more often as negatives.
# Without this, common words like "the" would be negatives nearly every time.

# %%
# Build the noise distribution for negative sampling
word_freqs = np.array([word_counts[idx2word[i]] for i in range(V)], dtype=np.float64)
word_freqs_075 = word_freqs ** 0.75           # Apply 3/4 power smoothing
noise_dist = word_freqs_075 / word_freqs_075.sum()  # Normalize to probability

print("Negative sampling distribution (unigram^0.75):")
print(f"{'Word':>10} {'Raw freq':>10} {'P(neg)':>10}")
for i in range(V):
    print(f"{idx2word[i]:>10} {word_counts[idx2word[i]]:>10} {noise_dist[i]:>10.4f}")

# %% [markdown]
# Notice how "the" (freq=14) has its sampling probability **reduced** relative to rare words.
# Without the 0.75 power, "the" would dominate negative samples.

# %% [markdown]
# ## Step 4: The Skip-Gram Model (PyTorch)
#
# ### Architecture
# ```
# center_word_idx → Embedding_center → vector (dim=D)
#                                           ↓  dot product
# context_word_idx → Embedding_context → vector (dim=D) → sigmoid → loss
# ```
#
# **Why two embedding matrices?**
# - `Embedding_center`: represents a word when it's the center/target
# - `Embedding_context`: represents a word when it's in the context
# - Using separate matrices prevents a degenerate solution where all vectors collapse
#   to the same point (if shared, maximizing self-similarity would minimize loss)
# - After training, we use only the **center embeddings** as our word vectors

# %%
class SkipGramNegSampling(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        # Two separate embedding matrices
        self.center_embed = nn.Embedding(vocab_size, embed_dim)
        self.context_embed = nn.Embedding(vocab_size, embed_dim)
        
        # Initialize with small random values (important!)
        # Large init → sigmoid saturates → gradients vanish
        nn.init.uniform_(self.center_embed.weight, -0.5/embed_dim, 0.5/embed_dim)
        nn.init.uniform_(self.context_embed.weight, -0.5/embed_dim, 0.5/embed_dim)
    
    def forward(self, center_ids, context_ids, neg_ids):
        """
        Args:
            center_ids:  (batch_size,) — center word indices
            context_ids: (batch_size,) — positive context word indices
            neg_ids:     (batch_size, k) — negative sample indices
        Returns:
            loss: scalar
        """
        # Look up embeddings
        center_vecs = self.center_embed(center_ids)     # (B, D)
        context_vecs = self.context_embed(context_ids)   # (B, D)
        neg_vecs = self.context_embed(neg_ids)           # (B, k, D)
        
        # POSITIVE: dot product → sigmoid → log
        # We want this to be HIGH (these words do co-occur)
        pos_dots = (center_vecs * context_vecs).sum(dim=1)  # (B,)
        pos_loss = -F.logsigmoid(pos_dots)                   # (B,)
        
        # NEGATIVE: dot product → sigmoid(-x) → log
        # We want dot product to be LOW (these words don't co-occur)
        # center_vecs.unsqueeze(1): (B, 1, D) for broadcasting with (B, k, D)
        neg_dots = torch.bmm(neg_vecs, center_vecs.unsqueeze(2)).squeeze(2)  # (B, k)
        neg_loss = -F.logsigmoid(-neg_dots).sum(dim=1)  # (B,)
        
        return (pos_loss + neg_loss).mean()

# Instantiate
EMBED_DIM = 3  # Tiny for visualization (use 100 in assignment)
NUM_NEG = 2    # Negative samples per pair (use 5 in assignment)

model = SkipGramNegSampling(V, EMBED_DIM)
print(model)
print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")
print(f"  = 2 × {V} × {EMBED_DIM} = {2*V*EMBED_DIM}")

# %% [markdown]
# ### 🔍 Understanding the forward pass
#
# For one training example: center="king", context="throne", negatives=["mat","chased"]
#
# 1. Look up king's center embedding: `v_king = [0.12, -0.05, 0.08]`
# 2. Look up throne's context embedding: `v_throne = [0.15, 0.03, -0.02]`
# 3. Positive dot product: `v_king · v_throne = 0.12×0.15 + (-0.05)×0.03 + 0.08×(-0.02) = 0.0148`
# 4. Positive loss: `-log(σ(0.0148)) ≈ 0.686` (high because dot product is near 0)
# 5. After training: dot product should be HIGH → loss LOW
#
# For negatives (mat, chased): dot products should be LOW → sigmoid(-x) should be high

# %% [markdown]
# ## Step 5: Training Loop
#
# ### What happens in each step?
# 1. **Sample a batch** of (center, context) pairs
# 2. **Sample negatives** for each pair from noise distribution
# 3. **Forward pass:** compute loss (how wrong are our predictions?)
# 4. **Backward pass:** compute gradients (which direction to adjust each embedding?)
# 5. **Optimizer step:** update embeddings in the gradient direction
#
# ### Learning rate schedule
# Word2Vec uses linear decay: start at 0.025, decrease to near 0.
# This means early updates are large (explore), late updates are small (fine-tune).

# %%
EPOCHS = 100  # More epochs needed for tiny corpus (use 10 for Brown Corpus)
BATCH_SIZE = 16
LR_START = 0.025
LR_MIN = 0.0001

optimizer = torch.optim.SGD(model.parameters(), lr=LR_START)

# Training!
losses = []
for epoch in range(EPOCHS):
    # Shuffle pairs each epoch
    random.shuffle(pairs)
    epoch_loss = 0.0
    num_batches = 0
    
    for i in range(0, len(pairs), BATCH_SIZE):
        batch = pairs[i:i+BATCH_SIZE]
        centers = torch.tensor([p[0] for p in batch])
        contexts = torch.tensor([p[1] for p in batch])
        
        # Sample negatives from noise distribution
        neg_samples = torch.tensor(
            np.random.choice(V, size=(len(batch), NUM_NEG), p=noise_dist)
        )
        
        # Forward
        loss = model(centers, contexts, neg_samples)
        
        # Backward
        optimizer.zero_grad()  # Clear old gradients
        loss.backward()        # Compute new gradients
        optimizer.step()       # Update parameters
        
        epoch_loss += loss.item()
        num_batches += 1
    
    # Linear LR decay
    lr = max(LR_MIN, LR_START * (1 - epoch / EPOCHS))
    for pg in optimizer.param_groups:
        pg['lr'] = lr
    
    avg_loss = epoch_loss / num_batches
    losses.append(avg_loss)
    if epoch % 20 == 0 or epoch == EPOCHS - 1:
        print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | LR: {lr:.5f}")

# %% [markdown]
# ### 🔍 Interpreting the training
# - **Loss should decrease** — the model is getting better at predicting context
# - **If loss increases:** LR too high, or negatives are too easy/hard
# - **If loss plateaus early:** model capacity (embed_dim) might be too small

# %%
# Plot the loss curve
try:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 3))
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Skip-Gram Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
except ImportError:
    print("matplotlib not available, skipping plot")
    print(f"Loss went from {losses[0]:.4f} to {losses[-1]:.4f}")

# %% [markdown]
# ## Step 6: Extract and Evaluate Embeddings

# %%
# Get the center embeddings (these are our word vectors)
word_vectors = model.center_embed.weight.detach().numpy()

print("Learned Word2Vec embeddings:")
for i, w in enumerate(vocab):
    print(f"  {w:>10}: {word_vectors[i].round(3)}")

# Nearest neighbors
def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

print("\n--- Nearest Neighbors ---")
for query in ["king", "cat", "sat"]:
    q_vec = word_vectors[word2idx[query]]
    sims = [(idx2word[i], cosine_sim(q_vec, word_vectors[i]))
            for i in range(V) if i != word2idx[query]]
    sims.sort(key=lambda x: -x[1])
    print(f"\n'{query}' →", [(w, f"{s:.3f}") for w, s in sims[:3]])

# %% [markdown]
# ## Step 7: Save as .pt
#
# The assignment requires saving embeddings as `.pt` files.

# %%
w2v_data = {
    "embeddings": model.center_embed.weight.detach().clone(),
    "word2idx": word2idx,
    "idx2word": idx2word,
}
# torch.save(w2v_data, "embeddings/w2v_embeddings.pt")
print(f"Would save: {w2v_data['embeddings'].shape} tensor + vocab mappings")

# %% [markdown]
# ## 📋 Mapping to Assignment
#
# | Toy Example | Assignment |
# |---|---|
# | 8 sentences | `nltk.corpus.brown.sents()` (~57k sentences) |
# | All words kept | `min_count=5`, rare → `<UNK>` |
# | `EMBED_DIM=3` | `EMBED_DIM=100` |
# | `NUM_NEG=2` | `NUM_NEG=5` |
# | `EPOCHS=100` (tiny data needs more) | `EPOCHS=10` (large data needs fewer) |
# | `BATCH_SIZE=16` | `BATCH_SIZE=512` or higher |
# | No subsampling | Subsample frequent words with threshold `1e-3` |
# | Fixed window=2 | Dynamic window: `random.randint(1, 5)` per center word |
# | SGD with linear decay | Same — this is the standard for Word2Vec |
# | Print to screen | `torch.save(data, "w2v_embeddings.pt")` |
#
# ## ⚠️ Common Pitfalls
#
# 1. **Forgetting to exclude the center word from negatives** — if the center word is sampled
#    as its own negative, gradients cancel out and learning stalls
# 2. **Not shuffling pairs each epoch** — SGD assumes random order; sequential order
#    creates correlated batches → poor convergence
# 3. **Using Adam instead of SGD** — Adam works but produces slightly worse embeddings
#    for Word2Vec; the original paper uses SGD with linear decay for a reason
# 4. **Too many negatives (k>20)** — makes the model too conservative, slow to learn
# 5. **Not normalizing before cosine similarity** — raw dot product ≠ cosine similarity

# %%
