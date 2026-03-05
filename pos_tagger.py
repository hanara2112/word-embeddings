#!/usr/bin/env python3
import os
import sys
import pickle
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import nltk
nltk.data.path.insert(0, './nltk_data')
from nltk.corpus import brown

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


CONTEXT_WINDOW = 2        # C — use 2 words on each side  → (2*2+1)=5 tokens
HIDDEN_DIM     = 256      # hidden layer width
DROPOUT        = 0.3
BATCH_SIZE     = 512
EPOCHS         = 15
LR             = 1e-3
FREEZE_EMB     = False    # False → fine-tune embeddings during training
SEED           = 42
PAD_TOKEN      = '<PAD>'

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
EMB_DIR   = os.path.join(BASE_DIR, 'embeddings')
PLOT_DIR  = os.path.join(BASE_DIR, 'plots')
GLOVE_PATH = os.path.join(
    EMB_DIR,
    'wiki_giga_2024_100_MFT20_vectors_seed_2024_alpha_0.75_eta_0.05.050_combined.txt',
)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ╔══════════════════════════════════════════════════════════════╗
# ║                        DATA                                ║
# ╚══════════════════════════════════════════════════════════════╝

def load_tagged_sentences():
    """
    Load Brown corpus with universal POS tags.
    Returns list of [(word, tag), …] sentences.
    Words are lowercased here; punctuation tokens are kept because they
    carry POS information (tag = '.').
    """
    raw = list(brown.tagged_sents(tagset='universal'))
    sents = [[(w.lower(), t) for w, t in s] for s in raw]
    return sents


def split_data(sentences, train_frac=0.8, val_frac=0.1, seed=SEED):
    """Shuffle and split into train / val / test (80 / 10 / 10)."""
    rng = random.Random(seed)
    idx = list(range(len(sentences)))
    rng.shuffle(idx)
    n = len(idx)
    t1 = int(n * train_frac)
    t2 = int(n * (train_frac + val_frac))
    return (
        [sentences[i] for i in idx[:t1]],
        [sentences[i] for i in idx[t1:t2]],
        [sentences[i] for i in idx[t2:]],
    )


def build_tag_map(sentences):
    """
    Build tag → index mapping from all sentences.
    Returns tag2idx dict and idx2tag dict.
    """
    tags = sorted({t for s in sentences for _, t in s})
    t2i  = {t: i for i, t in enumerate(tags)}
    i2t  = {i: t for t, i in t2i.items()}
    return t2i, i2t


# ╔══════════════════════════════════════════════════════════════╗
# ║                    EMBEDDING LOADERS                        ║
# ╚══════════════════════════════════════════════════════════════╝

def load_svd_embeddings():
    """Return (embedding_matrix [V×D], word2idx, idx2word)."""
    emb = torch.load(os.path.join(EMB_DIR, 'svd.pt'), weights_only=True).numpy()
    with open(os.path.join(EMB_DIR, 'svd_meta.pkl'), 'rb') as f:
        meta = pickle.load(f)
    return emb, meta['word2idx'], meta['idx2word']


def load_w2v_embeddings():
    """Return (embedding_matrix [V×D], word2idx, idx2word)."""
    emb = torch.load(os.path.join(EMB_DIR, 'w2v.pt'), weights_only=True).numpy()
    with open(os.path.join(EMB_DIR, 'w2v_meta.pkl'), 'rb') as f:
        meta = pickle.load(f)
    return emb, meta['word2idx'], meta['idx2word']


def load_glove_embeddings(reference_vocab):
    """
    Load pretrained GloVe vectors filtered to a reference vocabulary
    (union of words that appear in the tagged corpus).
    Returns (embedding_matrix, word2idx, idx2word).
    """
    vectors = {}
    print("  Scanning GloVe file …")
    with open(GLOVE_PATH, 'r', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            parts = line.rstrip().split(' ')
            word  = parts[0]
            if word in reference_vocab:
                vec = np.array(parts[1:], dtype=np.float32)
                if len(vec) == 100:
                    vectors[word] = vec
            if (i + 1) % 200_000 == 0:
                print(f"    {i+1:,} lines, {len(vectors)} matches")
    words = sorted(vectors.keys())
    w2i   = {w: i for i, w in enumerate(words)}
    i2w   = {i: w for w, i in w2i.items()}
    mat   = np.array([vectors[w] for w in words], dtype=np.float32)
    print(f"  GloVe: {mat.shape[0]} words × {mat.shape[1]}d")
    return mat, w2i, i2w


# ╔══════════════════════════════════════════════════════════════╗
# ║                       DATASET                              ║
# ╚══════════════════════════════════════════════════════════════╝

class POSWindowDataset(Dataset):
    """
    For every token in every sentence, produce:
        X = concatenated embedding indices of the context window  (2C+1 ints)
        y = tag index
    Out-of-vocabulary words map to a dedicated <UNK>/<PAD> index.
    Boundary tokens map to the <PAD> index.
    """

    def __init__(self, sentences, word2idx, tag2idx, context=CONTEXT_WINDOW):
        super().__init__()
        self.xs = []   # list of int-arrays  of length 2C+1
        self.ys = []   # list of ints (tag indices)

        pad_idx = word2idx.get(PAD_TOKEN)
        unk_idx = word2idx.get('<UNK>', pad_idx)

        for sent in sentences:
            words = [w for w, _ in sent]
            tags  = [t for _, t in sent]
            n = len(words)
            for i in range(n):
                window = []
                for j in range(i - context, i + context + 1):
                    if j < 0 or j >= n:
                        window.append(pad_idx)
                    else:
                        window.append(word2idx.get(words[j], unk_idx))
                self.xs.append(window)
                self.ys.append(tag2idx[tags[i]])

        self.xs = torch.tensor(self.xs, dtype=torch.long)
        self.ys = torch.tensor(self.ys, dtype=torch.long)

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, idx):
        return self.xs[idx], self.ys[idx]


# ╔══════════════════════════════════════════════════════════════╗
# ║                        MODEL                               ║
# ╚══════════════════════════════════════════════════════════════╝

class POSMlp(nn.Module):
    """
    Embedding → concat → FC → ReLU → drop → FC → ReLU → drop → FC → softmax

    The embedding layer is initialised from pre-trained weights.
    An extra row is appended for <PAD>.
    """

    def __init__(self, pretrained_weights: np.ndarray, num_tags: int,
                 context: int = CONTEXT_WINDOW,
                 hidden: int = HIDDEN_DIM,
                 dropout: float = DROPOUT,
                 freeze: bool = FREEZE_EMB):
        super().__init__()

        vocab_size, embed_dim = pretrained_weights.shape

        # Append a zero vector for <PAD> at index = vocab_size
        pad_vec     = np.zeros((1, embed_dim), dtype=np.float32)
        init_matrix = np.vstack([pretrained_weights, pad_vec])

        self.embedding = nn.Embedding.from_pretrained(
            torch.tensor(init_matrix, dtype=torch.float32),
            freeze=freeze,
            padding_idx=vocab_size,      # <PAD> index
        )

        input_dim = (2 * context + 1) * embed_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_tags),
        )

    def forward(self, x):
        """
        x : (B, 2C+1) — indices into the embedding table
        """
        e = self.embedding(x)          # (B, 2C+1, D)
        e = e.view(e.size(0), -1)      # (B, (2C+1)*D)
        return self.net(e)             # (B, num_tags)


# ╔══════════════════════════════════════════════════════════════╗
# ║                    TRAIN / EVALUATE                         ║
# ╚══════════════════════════════════════════════════════════════╝

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        loss   = criterion(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss    += loss.item() * xb.size(0)
        total_correct += (logits.argmax(1) == yb).sum().item()
        total_samples += xb.size(0)
    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    total_loss, total_samples = 0.0, 0
    criterion = nn.CrossEntropyLoss()
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        loss   = criterion(logits, yb)
        total_loss    += loss.item() * xb.size(0)
        total_samples += xb.size(0)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(yb.cpu().numpy())
    avg_loss = total_loss / total_samples
    acc  = accuracy_score(all_labels, all_preds)
    f1   = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return avg_loss, acc, f1, np.array(all_labels), np.array(all_preds)


def run_experiment(name, emb_matrix, word2idx,
                   train_sents, val_sents, test_sents,
                   tag2idx, idx2tag):
    """
    Full training + evaluation pipeline for one embedding variant.
    Returns (test_acc, test_f1, true_labels, predicted_labels).
    """
    num_tags  = len(tag2idx)
    vocab_size = emb_matrix.shape[0]

    # The <PAD> token will get index = vocab_size (appended inside POSMlp).
    # Prepare word2idx copy with <PAD> mapped to that index.
    w2i = dict(word2idx)
    w2i[PAD_TOKEN] = vocab_size   # point to the zero-padded row

    print(f"\n{'─'*60}")
    print(f"  Experiment: {name}")
    print(f"  embed dim={emb_matrix.shape[1]}, vocab={vocab_size}, "
          f"tags={num_tags}, window={CONTEXT_WINDOW}")
    print(f"  freeze_emb={FREEZE_EMB}, hidden={HIDDEN_DIM}, "
          f"dropout={DROPOUT}, lr={LR}, epochs={EPOCHS}")
    print(f"{'─'*60}")

    # ── Datasets ──────────────────────────────────────────────
    train_ds = POSWindowDataset(train_sents, w2i, tag2idx)
    val_ds   = POSWindowDataset(val_sents,   w2i, tag2idx)
    test_ds  = POSWindowDataset(test_sents,  w2i, tag2idx)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

    print(f"  train={len(train_ds)},  val={len(val_ds)},  test={len(test_ds)} samples")

    # ── Model ─────────────────────────────────────────────────
    model = POSMlp(emb_matrix, num_tags, freeze=FREEZE_EMB).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  parameters: {total_params:,} total, {train_params:,} trainable")

    # ── Training loop ─────────────────────────────────────────
    best_val_f1 = 0.0
    best_state  = None

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_dl, criterion, optimizer)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_dl)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            marker = ' ★'
        else:
            marker = ''

        print(f"  epoch {epoch:2d}/{EPOCHS}  "
              f"train loss={train_loss:.4f} acc={train_acc:.4f}  │  "
              f"val loss={val_loss:.4f} acc={val_acc:.4f} F1={val_f1:.4f}{marker}")

    # ── Test with best model ──────────────────────────────────
    model.load_state_dict(best_state)
    model.to(DEVICE)
    test_loss, test_acc, test_f1, y_true, y_pred = evaluate(model, test_dl)

    print(f"\n  ► TEST  acc={test_acc:.4f}  macro-F1={test_f1:.4f}")

    tag_names = [idx2tag[i] for i in range(num_tags)]
    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=tag_names, zero_division=0))

    return test_acc, test_f1, y_true, y_pred, tag_names


# ╔══════════════════════════════════════════════════════════════╗
# ║                  CONFUSION MATRIX PLOT                      ║
# ╚══════════════════════════════════════════════════════════════╝

def plot_confusion_matrix(y_true, y_pred, tag_names, title, save_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)

    n = len(tag_names)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(tag_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(tag_names, fontsize=9)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')

    # Annotate cells
    for i in range(n):
        for j in range(n):
            val  = cm_norm[i, j]
            cnt  = cm[i, j]
            text = f'{val:.2f}\n({cnt})'
            color = 'white' if val > 0.5 else 'black'
            ax.text(j, i, text, ha='center', va='center', fontsize=7, color=color)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved confusion matrix → {save_path}")


# ╔══════════════════════════════════════════════════════════════╗
# ║                          MAIN                              ║
# ╚══════════════════════════════════════════════════════════════╝

def main():
    print("═" * 60)
    print("  POS Tagger — Multi-Layer Perceptron")
    print("═" * 60)

    # ── 1. Load tagged sentences ──────────────────────────────
    print("\n[1/6] Loading Brown corpus (universal tagset) …")
    tagged_sents = load_tagged_sentences()
    print(f"  {len(tagged_sents)} sentences")

    # ── 2. Split ──────────────────────────────────────────────
    print("\n[2/6] Splitting data (80 / 10 / 10) …")
    train_sents, val_sents, test_sents = split_data(tagged_sents)
    print(f"  train={len(train_sents)}, val={len(val_sents)}, test={len(test_sents)}")

    # ── 3. Tag map ────────────────────────────────────────────
    tag2idx, idx2tag = build_tag_map(tagged_sents)
    print(f"\n  Tags ({len(tag2idx)}): {list(tag2idx.keys())}")

    # ── 4. Collect all words from tagged corpus  ──────────────
    #    (needed to filter GloVe and to know the full word set)
    all_words = {w for s in tagged_sents for w, _ in s}
    print(f"  Unique words in tagged corpus: {len(all_words)}")

    # ── 5. Load embeddings ────────────────────────────────────
    print("\n[3/6] Loading SVD embeddings …")
    svd_emb, svd_w2i, svd_i2w = load_svd_embeddings()
    print(f"  {svd_emb.shape}")

    print("\n[4/6] Loading Word2Vec embeddings …")
    w2v_emb, w2v_w2i, w2v_i2w = load_w2v_embeddings()
    print(f"  {w2v_emb.shape}")

    print("\n[5/6] Loading pretrained GloVe embeddings …")
    glove_emb, glove_w2i, glove_i2w = load_glove_embeddings(all_words)

    # ── 6. Run experiments ────────────────────────────────────
    print("\n[6/6] Running experiments …")
    os.makedirs(PLOT_DIR, exist_ok=True)

    results = {}

    for name, emb, w2i in [
        ('SVD (100d)',        svd_emb,   svd_w2i),
        ('Word2Vec (50d)',    w2v_emb,   w2v_w2i),
        ('Pretrained (100d)', glove_emb, glove_w2i),
    ]:
        acc, f1, y_true, y_pred, tag_names = run_experiment(
            name, emb, w2i,
            train_sents, val_sents, test_sents,
            tag2idx, idx2tag,
        )
        results[name] = (acc, f1, y_true, y_pred, tag_names)

    # ── Summary table ─────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  Summary")
    print("═" * 60)
    print(f"  {'Model':<25} {'Accuracy':>10} {'Macro-F1':>10}")
    print(f"  {'─'*45}")
    best_name, best_f1 = None, 0.0
    for name, (acc, f1, _, _, _) in results.items():
        star = ''
        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            star = ' ★'
        print(f"  {name:<25} {acc:>10.4f} {f1:>10.4f}{star}")

    # ── Confusion matrix for best model ───────────────────────
    if best_name:
        acc, f1, y_true, y_pred, tag_names = results[best_name]
        safe_name = best_name.replace(' ', '_').replace('(', '').replace(')', '')
        plot_confusion_matrix(
            y_true, y_pred, tag_names,
            title=f'Confusion Matrix — {best_name} (F1={f1:.4f})',
            save_path=os.path.join(PLOT_DIR, f'confusion_{safe_name}.png'),
        )

    print("\nDone.")


if __name__ == '__main__':
    main()
