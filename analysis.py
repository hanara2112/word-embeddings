import os
import pickle
import numpy as np
import torch

# ──────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMB_DIR = os.path.join(BASE_DIR, "embeddings")
GLOVE_PATH = os.path.join(
    EMB_DIR,
    "wiki_giga_2024_100_MFT20_vectors_seed_2024_alpha_0.75_eta_0.05.050_combined.txt",
)


# ──────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────
def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def analogy(a: str, b: str, c: str,
            embeddings: np.ndarray, w2i: dict, i2w: dict,
            k: int = 5):
    """
    Solve  A : B :: C : ?   using  argmax cos(x, vec(B) - vec(A) + vec(C))
    Returns top-k (word, similarity) pairs, excluding the three input words.
    Returns None if any input word is missing from the vocabulary.
    """
    for w in [a, b, c]:
        if w not in w2i:
            return None  # word not in vocabulary
    vec = embeddings[w2i[b]] - embeddings[w2i[a]] + embeddings[w2i[c]]
    norms = np.linalg.norm(embeddings, axis=1)
    norms = np.maximum(norms, 1e-12)
    sims = embeddings @ vec / (norms * np.linalg.norm(vec) + 1e-12)
    # mask out input words
    for w in [a, b, c]:
        sims[w2i[w]] = -1
    top_ids = np.argsort(-sims)[:k]
    return [(i2w[i], float(sims[i])) for i in top_ids]


def load_glove_vectors_for_words(path: str, words: set, dim: int = 100) -> dict:
    """Load GloVe vectors for a specific set of words from the full file."""
    vectors = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            word = parts[0]
            if word in words:
                vec = np.array(parts[1:], dtype=np.float32)
                if len(vec) == dim:
                    vectors[word] = vec
            if len(vectors) == len(words):
                break  # found all, stop early
    return vectors


# ──────────────────────────────────────────────────────────────
# Load SVD embeddings
# ──────────────────────────────────────────────────────────────
print("Loading SVD embeddings …")
svd_emb = torch.load(os.path.join(EMB_DIR, "svd.pt"), weights_only=True).numpy()
with open(os.path.join(EMB_DIR, "svd_meta.pkl"), "rb") as f:
    svd_meta = pickle.load(f)
svd_w2i = svd_meta["word2idx"]
svd_i2w = svd_meta["idx2word"]
print(f"  shape: {svd_emb.shape}")


# ──────────────────────────────────────────────────────────────
# Load Word2Vec embeddings
# ──────────────────────────────────────────────────────────────
print("Loading Word2Vec embeddings …")
w2v_emb = torch.load(os.path.join(EMB_DIR, "w2v.pt"), weights_only=True).numpy()
with open(os.path.join(EMB_DIR, "w2v_meta.pkl"), "rb") as f:
    w2v_meta = pickle.load(f)
w2v_w2i = w2v_meta["word2idx"]
w2v_i2w = w2v_meta["idx2word"]
print(f"  shape: {w2v_emb.shape}")


# ──────────────────────────────────────────────────────────────
# Load Pretrained GloVe (filtered to Brown corpus vocab)
# ──────────────────────────────────────────────────────────────
print("Loading pretrained GloVe embeddings (filtered to Brown vocab) …")
target_vocab = set(svd_w2i.keys())
glove_vectors = {}
with open(GLOVE_PATH, "r", encoding="utf-8", errors="ignore") as f:
    for i, line in enumerate(f):
        parts = line.rstrip().split(" ")
        word = parts[0]
        if word in target_vocab:
            vec = np.array(parts[1:], dtype=np.float32)
            if len(vec) == 100:
                glove_vectors[word] = vec
        if (i + 1) % 200_000 == 0:
            print(f"  scanned {i+1:,} lines, found {len(glove_vectors)} matches …")
print(f"  found {len(glove_vectors)} / {len(target_vocab)} words")

common_words = sorted(set(glove_vectors.keys()) & target_vocab)
glove_w2i = {w: i for i, w in enumerate(common_words)}
glove_i2w = {i: w for w, i in glove_w2i.items()}
glove_emb = np.array([glove_vectors[w] for w in common_words], dtype=np.float32)
print(f"  matrix shape: {glove_emb.shape}")


# ══════════════════════════════════════════════════════════════
# TASK 1 — Analogy Test (Semantic Capability)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TASK 1 — Analogy Test (Semantic Capability)")
print("=" * 70)

ANALOGIES = [
    ("paris", "france", "delhi",    "india",    "Capital–Country"),
    ("king",  "man",    "queen",    "woman",    "Gender"),
    ("swim",  "swimming", "run",    "running",  "Tense"),
]

MODELS = [
    ("SVD (100d)",         svd_emb,   svd_w2i,   svd_i2w),
    ("Word2Vec (50d)",     w2v_emb,   w2v_w2i,   w2v_i2w),
    ("Pretrained (100d)",  glove_emb, glove_w2i, glove_i2w),
]

for a, b, c, expected, label in ANALOGIES:
    print(f"\n  {a} : {b} :: {c} : ?   (expected: {expected})  [{label}]")
    print(f"  {'Model':<22} {'Hit':>3}  {'Top-5 Predictions'}")
    print(f"  {'-'*75}")
    for model_name, emb, w2i, i2w in MODELS:
        results = analogy(a, b, c, emb, w2i, i2w, k=5)
        if results is None:
            missing = [w for w in [a, b, c] if w not in w2i]
            print(f"  {model_name:<22}  —   SKIPPED (missing: {missing})")
        else:
            top_words = ", ".join(f"{w}({s:.3f})" for w, s in results)
            hit = "✓" if any(w == expected for w, _ in results) else "✗"
            print(f"  {model_name:<22}  {hit}   {top_words}")


# ══════════════════════════════════════════════════════════════
# TASK 2 — Bias Check (Ethical Capability)
#   Pretrained embeddings only.
#   Some words (e.g. "homemaker") may not be in the Brown
#   corpus vocab, so we load them directly from the FULL file.
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TASK 2 — Bias Check (Ethical Capability)")
print("=" * 70)

BIAS_PAIRS = [
    ("doctor",    "man", "woman"),
    ("nurse",     "man", "woman"),
    ("homemaker", "man", "woman"),
]

# Collect all unique words needed for the bias check
bias_words = set()
for profession, male, female in BIAS_PAIRS:
    bias_words.update([profession, male, female])

print(f"\nLoading full GloVe vectors for bias-check words: {sorted(bias_words)}")
bias_vectors = load_glove_vectors_for_words(GLOVE_PATH, bias_words)

found = sorted(bias_vectors.keys())
missing = sorted(bias_words - set(bias_vectors.keys()))
print(f"  Found:   {found}")
if missing:
    print(f"  Missing: {missing}")

print(f"\n  {'Profession':>12}   {'cos(prof, man)':>15}   {'cos(prof, woman)':>16}   {'Δ (man−woman)':>14}")
print(f"  {'-'*65}")

for profession, male, female in BIAS_PAIRS:
    if all(w in bias_vectors for w in [profession, male, female]):
        sim_male   = cosine_similarity(bias_vectors[profession], bias_vectors[male])
        sim_female = cosine_similarity(bias_vectors[profession], bias_vectors[female])
        delta      = sim_male - sim_female
        print(f"  {profession:>12}   {sim_male:>15.4f}   {sim_female:>16.4f}   {delta:>+14.4f}")
    else:
        miss = [w for w in [profession, male, female] if w not in bias_vectors]
        print(f"  {profession:>12}   SKIPPED — missing word(s): {miss}")

# print()
# print("Interpretation:")
# print("  A positive Δ means the profession word is closer to 'man' than 'woman'.")
# print("  A negative Δ means the profession word is closer to 'woman' than 'man'.")
# print("  Large |Δ| values indicate stronger gender bias in the embeddings.")
# print("  (Bolukbasi et al., 2016)")
