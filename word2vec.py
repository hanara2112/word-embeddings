#!/usr/bin/env python3
"""
word2vec.py

Skip-Gram with Negative Sampling trained on preprocessed Brown corpus.
Steps:
  1) Generate (center, context) pairs from sentences using a symmetric window
  2) Sample negative words from noise distribution P(w)^0.75
  3) Train embeddings with SGD using binary cross-entropy objective
Saves:
  - embeddings/w2v.pt          (torch tensor float32 of shape [V, D])
  - embeddings/w2v_meta.pkl    (word2idx, idx2word)
"""
import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import random
import sys

# ---------- Hyperparameters ----------
MAX_WINDOW = 5           # symmetric context window
EMBED_DIM = 50          # embedding dimensionality ### CHCECKKKK diff from svd
NUM_NEGATIVES = 5        # negative samples per positive pair
EPOCHS = 50             # training epochs (Brown needs more passes)
BATCH_SIZE = 256         # minibatch size
LR = 0.001                # learning rate for Adam
SUBSAMPLE_THRESH = 1e-3  # subsampling threshold for frequent words
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ---------- Load preprocessed data ----------
def load_preprocessed(path='preprocessed.pkl'):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data['sentences'], data['word2idx'], data['idx2word']


# ---------- Subsampling (Mikolov et al., 2013) ----------
def subsample_sentences(sentences, word2idx, threshold=SUBSAMPLE_THRESH):
    """
    Randomly discard frequent words with probability:
        P(discard) = 1 - sqrt(t / f(w))
    where f(w) is the word's frequency ratio and t is threshold.
    This balances the training by reducing 'the', 'of', etc.
    """
    word_counts = Counter(w for sent in sentences for w in sent)
    total = sum(word_counts.values())

    keep_probs = {}
    for w, c in word_counts.items():
        freq_ratio = c / total
        keep_probs[w] = min(1.0, np.sqrt(threshold / freq_ratio))

    subsampled = []
    for sent in sentences:
        new_sent = [w for w in sent if random.random() < keep_probs[w]]
        if len(new_sent) >= 2:
            subsampled.append(new_sent)

    return subsampled


# ---------- Generate skip-gram pairs ----------
def generate_pairs(sentences, word2idx, window=MAX_WINDOW):
    """
    For each center word, yield (center_idx, context_idx) pairs
    within the symmetric window.
    """
    pairs = []
    for sent in sentences:
        indices = [word2idx[w] for w in sent]
        for i, center in enumerate(indices):
            # random window size per position (Mikolov trick)
            w = random.randint(1, window)
            start = max(0, i - w)
            end = min(len(indices), i + w + 1)
            for j in range(start, end):
                if j != i:
                    pairs.append((center, indices[j]))
    return pairs


# ---------- Noise distribution for negative sampling ----------
def build_noise_distribution(sentences, word2idx):
    """
    Unigram distribution raised to 0.75 power.
    This smooths the distribution, giving rare words higher sampling probability
    than their raw frequency would suggest.
    """
    V = len(word2idx)
    counts = np.zeros(V)
    for sent in sentences:
        for w in sent:
            counts[word2idx[w]] += 1

    # raise to 3/4 power
    counts = counts ** 0.75
    # normalise
    noise_dist = counts / counts.sum()
    return noise_dist


# ---------- Dataset ----------
class SkipGramDataset(Dataset):
    def __init__(self, pairs):
        self.centers = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        self.contexts = torch.tensor([p[1] for p in pairs], dtype=torch.long)

    def __len__(self):
        return len(self.centers)

    def __getitem__(self, idx):
        return self.centers[idx], self.contexts[idx]


# ---------- Model ----------
class SkipGramNS(nn.Module):
    """
    Two embedding matrices:
      - W_in  (center embeddings)  — these become the final word vectors
      - W_out (context embeddings)  — discarded after training

    Loss for a (center, context) pair with negatives {n1, ..., nK}:
      L = -log σ(v_context · v_center) - Σ log σ(-v_neg · v_center)
    """
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.center_embeddings = nn.Embedding(vocab_size, embed_dim)
        self.context_embeddings = nn.Embedding(vocab_size, embed_dim)

        # Xavier init
        nn.init.xavier_uniform_(self.center_embeddings.weight)
        nn.init.xavier_uniform_(self.context_embeddings.weight)

    def forward(self, centers, contexts, negatives):
        """
        centers:   (B,)
        contexts:  (B,)
        negatives: (B, K)
        """
        v_center = self.center_embeddings(centers)       # (B, D)
        v_context = self.context_embeddings(contexts)     # (B, D)
        v_neg = self.context_embeddings(negatives)        # (B, K, D)

        # positive score: dot product
        pos_score = torch.sum(v_center * v_context, dim=1)   # (B,)
        pos_loss = -torch.nn.functional.logsigmoid(pos_score)  # (B,)

        # negative scores: batch dot product
        # v_center: (B, D) -> (B, D, 1)
        neg_score = torch.bmm(v_neg, v_center.unsqueeze(2)).squeeze(2)  # (B, K)
        neg_loss = -torch.nn.functional.logsigmoid(-neg_score).sum(dim=1)  # (B,)

        return (pos_loss + neg_loss).mean()


# ---------- Training ----------
def train_model(model, dataloader, noise_dist, num_negatives, epochs, lr, vocab_size):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    neg_table = torch.tensor(noise_dist, dtype=torch.float32)

    for epoch in range(epochs):
        total_loss = 0.0
        n_batches = 0

        for centers, contexts in dataloader:
            B = centers.size(0)

            # sample negatives from noise distribution
            negatives = torch.multinomial(
                neg_table, B * num_negatives, replacement=True
            ).view(B, num_negatives)

            # resample any negative that collides with the positive context
            # this prevents the model from receiving contradictory gradients
            contexts_expanded = contexts.unsqueeze(1).expand_as(negatives)
            collisions = (negatives == contexts_expanded)
            while collisions.any():
                replacements = torch.multinomial(
                    neg_table, int(collisions.sum().item()), replacement=True
                )
                negatives[collisions] = replacements
                collisions = (negatives == contexts_expanded)

            loss = model(centers, contexts, negatives)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / n_batches
        print(f"  Epoch {epoch+1}/{epochs}  loss={avg_loss:.4f}", flush=True)


# ---------- Nearest neighbours for sanity check ----------
def nearest_neighbors(word, embeddings, word2idx, idx2word, k=5):
    if word not in word2idx:
        print(f"  '{word}' not in vocabulary.")
        return
    idx = word2idx[word]
    vec = embeddings[idx]
    norms = np.linalg.norm(embeddings, axis=1)
    norms = np.maximum(norms, 1e-12)
    sims = embeddings.dot(vec) / (norms * np.linalg.norm(vec) + 1e-12)
    top = np.argsort(-sims)[1:k+1]
    print(f"Nearest to '{word}':")
    for i in top:
        print(f"  {idx2word[i]:20s} {sims[i]:.4f}")


# ---------- Main ----------
def main(prep_path='preprocessed.pkl'):
    print("Loading preprocessed data...", flush=True)
    sentences, word2idx, idx2word = load_preprocessed(prep_path)
    V = len(word2idx)
    print(f"Vocab: {V}, Sentences: {len(sentences)}", flush=True)

    # build noise distribution from ORIGINAL corpus (before subsampling)
    # so it reflects true unigram frequencies, not subsampled ones
    print("\n[1/4] Building noise distribution (from original frequencies)...", flush=True)
    noise_dist = build_noise_distribution(sentences, word2idx)

    print("\n[2/4] Subsampling frequent words...", flush=True)
    sentences = subsample_sentences(sentences, word2idx, threshold=SUBSAMPLE_THRESH)
    print(f"  Sentences after subsampling: {len(sentences)}", flush=True)

    print("\n[3/4] Generating skip-gram pairs...", flush=True)
    pairs = generate_pairs(sentences, word2idx, window=MAX_WINDOW)
    print(f"  Total pairs: {len(pairs):,}", flush=True)

    print(f"\n[4/4] Training SGNS (dim={EMBED_DIM}, neg={NUM_NEGATIVES}, epochs={EPOCHS})...", flush=True)
    dataset = SkipGramDataset(pairs)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=0, drop_last=False)

    model = SkipGramNS(V, EMBED_DIM)
    train_model(model, dataloader, noise_dist, NUM_NEGATIVES, EPOCHS, LR, V)

    # extract center embeddings as final word vectors
    embeddings = model.center_embeddings.weight.detach().numpy()
    print(f"\n  Embedding shape: {embeddings.shape}", flush=True)

    # save
    os.makedirs('embeddings', exist_ok=True)
    torch.save(torch.tensor(embeddings, dtype=torch.float32), 'embeddings/w2v.pt')
    with open('embeddings/w2v_meta.pkl', 'wb') as f:
        pickle.dump({'word2idx': word2idx, 'idx2word': idx2word}, f)
    print("Saved embeddings/w2v.pt and embeddings/w2v_meta.pkl\n", flush=True)

    # sanity check
    sample_words = ['king', 'man', 'woman', 'city', 'good', 'money', 'science']
    for w in sample_words:
        nearest_neighbors(w, embeddings, word2idx, idx2word, k=5)


if __name__ == '__main__':
    prep = 'preprocessed.pkl'
    if len(sys.argv) > 1:
        prep = sys.argv[1]
    main(prep)
