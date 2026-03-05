"""
Preprocessing pipeline for Brown Corpus word embeddings.
Steps: lowercase → remove punctuation tokens → min frequency filtering → <UNK> replacement
"""

import re
import pickle
from collections import Counter

import nltk
nltk.data.path.insert(0, './nltk_data')
from nltk.corpus import brown


def load_sentences():
    """Load raw sentences from Brown corpus."""
    return [list(sent) for sent in brown.sents()]


def lowercase(sentences):
    """Lowercase all tokens."""
    return [[w.lower() for w in sent] for sent in sentences]


def remove_punctuation(sentences):
    """Remove tokens that are purely punctuation (no letters or digits)."""
    cleaned = []
    for sent in sentences:
        filtered = [w for w in sent if re.search(r'[a-z0-9]', w)]
        if filtered:
            cleaned.append(filtered)
    return cleaned


def apply_min_freq(sentences, min_freq=5):
    """Replace words below min_freq with <UNK>."""
    word_freq = Counter(w for sent in sentences for w in sent)
    vocab = {w for w, c in word_freq.items() if c >= min_freq}

    processed = [[w if w in vocab else '<UNK>' for w in sent] for sent in sentences]
    return processed, vocab


def build_word2idx(sentences):
    """Build word-to-index and index-to-word mappings."""
    all_words = sorted(set(w for sent in sentences for w in sent))
    word2idx = {w: i for i, w in enumerate(all_words)}
    idx2word = {i: w for w, i in word2idx.items()}
    return word2idx, idx2word


def print_stats(sentences, vocab_label=""):
    """Print corpus statistics."""
    all_words = [w for sent in sentences for w in sent]
    vocab = set(all_words)
    freq = Counter(all_words)

    print(f"--- {vocab_label} ---")
    print(f"  Sentences : {len(sentences)}")
    print(f"  Tokens    : {len(all_words)}")
    print(f"  Vocab size: {len(vocab)}")
    print(f"  Top 10    : {freq.most_common(10)}")
    print()


def preprocess(min_freq=5):
    """Run full preprocessing pipeline. Returns sentences, word2idx, idx2word."""

    print("Loading Brown corpus...")
    sentences = load_sentences()
    print_stats(sentences, "Raw")

    print("Lowercasing...")
    sentences = lowercase(sentences)
    print_stats(sentences, "After lowercase")

    print("Removing punctuation tokens...")
    sentences = remove_punctuation(sentences)
    print_stats(sentences, "After punctuation removal")

    print(f"Applying min frequency threshold (min_freq={min_freq})...")
    sentences, vocab = apply_min_freq(sentences, min_freq)
    print_stats(sentences, f"After min_freq={min_freq}")

    print("Building word2idx mappings...")
    word2idx, idx2word = build_word2idx(sentences)
    print(f"Final vocab size: {len(word2idx)}")

    return sentences, word2idx, idx2word


if __name__ == "__main__":
    MIN_FREQ = 5

    sentences, word2idx, idx2word = preprocess(min_freq=MIN_FREQ)

    # Save preprocessed data
    data = {
        'sentences': sentences,
        'word2idx': word2idx,
        'idx2word': idx2word,
    }
    with open('preprocessed.pkl', 'wb') as f:
        pickle.dump(data, f)

    print(f"\nSaved preprocessed data to preprocessed.pkl")
    print(f"  {len(sentences)} sentences, vocab size {len(word2idx)}")
