#!/usr/bin/env python3
"""
ablation_window.py — Context Window Ablation Study for POS Tagging

Tests window sizes 0, 1, 2, 3 using the best-performing embedding
(GloVe pretrained) and compares accuracy / macro-F1.

Produces:
  - Console table with results
  - plots/ablation_window.png — line plot of accuracy & F1 vs window size
"""

import os
import sys
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Reuse everything from the main tagger
from pos_tagger import (
    load_tagged_sentences, split_data, build_tag_map,
    load_svd_embeddings, load_w2v_embeddings, load_glove_embeddings,
    POSWindowDataset, POSMlp,
    train_one_epoch, evaluate,
    SEED, HIDDEN_DIM, DROPOUT, BATCH_SIZE, EPOCHS, LR, FREEZE_EMB,
    PAD_TOKEN, DEVICE, PLOT_DIR,
)

# ─── reproducibility ────────────────────────────────────────────
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ╔══════════════════════════════════════════════════════════════╗
# ║                  ABLATION LOOP                              ║
# ╚══════════════════════════════════════════════════════════════╝

def run_ablation(emb_name, emb_matrix, word2idx,
                 train_sents, val_sents, test_sents,
                 tag2idx, idx2tag,
                 windows=(0, 1, 2, 3)):
    """
    Train and evaluate one model per window size.
    Returns list of (window, test_acc, test_f1).
    """
    num_tags   = len(tag2idx)
    vocab_size = emb_matrix.shape[0]

    # Build word2idx with <PAD>
    w2i = dict(word2idx)
    w2i[PAD_TOKEN] = vocab_size

    results = []

    for win in windows:
        print(f"\n{'━'*60}")
        print(f"  Window = {win}  →  context = {2*win+1} tokens")
        print(f"{'━'*60}")

        # ── Datasets ──────────────────────────────────────────
        train_ds = POSWindowDataset(train_sents, w2i, tag2idx, context=win)
        val_ds   = POSWindowDataset(val_sents,   w2i, tag2idx, context=win)
        test_ds  = POSWindowDataset(test_sents,  w2i, tag2idx, context=win)

        train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
        test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

        print(f"  samples: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

        # ── Model (fresh for each window) ─────────────────────
        model = POSMlp(
            emb_matrix, num_tags,
            context=win,
            hidden=HIDDEN_DIM,
            dropout=DROPOUT,
            freeze=FREEZE_EMB,
        ).to(DEVICE)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LR)

        total_params = sum(p.numel() for p in model.parameters())
        train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  params: {total_params:,} total, {train_params:,} trainable")

        # ── Train ─────────────────────────────────────────────
        best_val_f1 = 0.0
        best_state  = None

        for epoch in range(1, EPOCHS + 1):
            train_loss, train_acc = train_one_epoch(model, train_dl, criterion, optimizer)
            val_loss, val_acc, val_f1, _, _ = evaluate(model, val_dl)

            marker = ' ★' if val_f1 > best_val_f1 else ''
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            print(f"  ep {epoch:2d}/{EPOCHS}  "
                  f"trn loss={train_loss:.4f} acc={train_acc:.4f}  │  "
                  f"val loss={val_loss:.4f} acc={val_acc:.4f} F1={val_f1:.4f}{marker}")

        # ── Test ──────────────────────────────────────────────
        model.load_state_dict(best_state)
        model.to(DEVICE)
        test_loss, test_acc, test_f1, _, _ = evaluate(model, test_dl)

        print(f"\n  ► TEST  acc={test_acc:.4f}  macro-F1={test_f1:.4f}")
        results.append((win, test_acc, test_f1))

    return results


# ╔══════════════════════════════════════════════════════════════╗
# ║                        PLOT                                 ║
# ╚══════════════════════════════════════════════════════════════╝

def plot_ablation(results, save_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    windows    = [r[0] for r in results]
    accuracies = [r[1] for r in results]
    f1s        = [r[2] for r in results]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.plot(windows, accuracies, marker='o', linewidth=2, label='Accuracy',
            color='#2563eb', markersize=8)
    ax.plot(windows, f1s,        marker='s', linewidth=2, label='Macro-F1',
            color='#dc2626', markersize=8)

    # Annotate each point
    for w, a, f in results:
        ax.annotate(f'{a:.3f}', (w, a), textcoords='offset points',
                    xytext=(0, 10), ha='center', fontsize=8, color='#2563eb')
        ax.annotate(f'{f:.3f}', (w, f), textcoords='offset points',
                    xytext=(0, -15), ha='center', fontsize=8, color='#dc2626')

    ax.set_xticks(windows)
    ax.set_xlabel('Context Window Size (C)', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Effect of Context Window Size on POS Tagging', fontsize=14,
                 fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=max(0, min(accuracies + f1s) - 0.05))

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Saved ablation plot → {save_path}")


# ╔══════════════════════════════════════════════════════════════╗
# ║                          MAIN                               ║
# ╚══════════════════════════════════════════════════════════════╝

def main():
    print("═" * 60)
    print("  Context Window Ablation Study")
    print("═" * 60)

    # ── Load data ─────────────────────────────────────────────
    print("\n[1/4] Loading Brown corpus …")
    tagged_sents = load_tagged_sentences()
    print(f"  {len(tagged_sents)} sentences")

    print("\n[2/4] Splitting data …")
    train_sents, val_sents, test_sents = split_data(tagged_sents)
    print(f"  train={len(train_sents)}, val={len(val_sents)}, test={len(test_sents)}")

    tag2idx, idx2tag = build_tag_map(tagged_sents)
    all_words = {w for s in tagged_sents for w, _ in s}

    # ── Load best embedding (GloVe pretrained) ────────────────
    print("\n[3/4] Loading pretrained GloVe embeddings …")
    glove_emb, glove_w2i, glove_i2w = load_glove_embeddings(all_words)

    # ── Ablation ──────────────────────────────────────────────
    print("\n[4/4] Running ablation over window sizes …")
    os.makedirs(PLOT_DIR, exist_ok=True)
    results = run_ablation(
        'GloVe (100d)', glove_emb, glove_w2i,
        train_sents, val_sents, test_sents,
        tag2idx, idx2tag,
        windows=[0, 1, 2, 3],
    )

    # ── Summary table ─────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  Ablation Results — Context Window Size")
    print("═" * 60)
    print(f"  {'Window':>8}  {'Context Tokens':>15}  {'Accuracy':>10}  {'Macro-F1':>10}")
    print(f"  {'─'*50}")
    for win, acc, f1 in results:
        tokens = 2 * win + 1
        print(f"  {win:>8}  {tokens:>15}  {acc:>10.4f}  {f1:>10.4f}")

    # ── Plot ──────────────────────────────────────────────────
    plot_ablation(results, os.path.join(PLOT_DIR, 'ablation_window.png'))

    print("\nDone.")


if __name__ == '__main__':
    main()
