# Word Embeddings & POS Tagging

Training word embeddings (SVD and Skip-Gram) on the Brown Corpus and using them for POS tagging with an MLP classifier.

## Requirements

```bash
pip install numpy scipy torch scikit-learn nltk matplotlib
```

The Brown Corpus is loaded via NLTK. If not already downloaded:

```bash
python -c "import nltk; nltk.download('brown'); nltk.download('universal_tagset')"
```

## Project Structure

| File                   | Description                                                                               |
| ---------------------- | ----------------------------------------------------------------------------------------- |
| `preprocess.py`      | Preprocessing pipeline: lowercase → remove punctuation → min-freq filtering →`<UNK>` |
| `svd_embeddings.py`  | Co-occurrence matrix → PPMI → Truncated SVD embeddings (Section 1.1)                    |
| `word2vec.py`        | Skip-Gram with Negative Sampling (Section 1.2)                                            |
| `analysis.py`        | Analogy tests (Section 2.1) and bias check (Section 2.2)                                  |
| `pos_tagger.py`      | MLP POS tagger with all 3 embedding variants (Section 3)                                  |
| `ablation_window.py` | Context window ablation study (bonus)                                                     |
| `embeddings/`        | Saved `.pt` embedding files and vocab metadata                                          |
| `plots/`             | Generated confusion matrices and analysis plots                                           |

## Running the Scripts

### Step 0 — Preprocessing

```bash
python preprocess.py
```

Produces `preprocessed.pkl` (tokenized Brown Corpus with vocabulary mappings).

### Step 1 — Train SVD Embeddings

```bash
python svd_embeddings.py
```

Builds co-occurrence matrix with distance weighting (window=5), applies PPMI transform, and runs truncated SVD (k=100). Saves `embeddings/svd.pt` and `embeddings/svd_meta.pkl`.

### Step 2 — Train Word2Vec (Skip-Gram)

```bash
python word2vec.py
```

Trains Skip-Gram with Negative Sampling (dim=50, window=5, neg=5, epochs=50). Saves `embeddings/w2v.pt` and `embeddings/w2v_meta.pkl`.

### Step 3 — Analysis (Analogies & Bias)

```bash
python analysis.py
```

Runs analogy tests (Paris:France::Delhi:?, King:Man::Queen:?, Swim:Swimming::Run:?) on all three embeddings (SVD, Word2Vec, Pretrained GloVe) and the bias check on pretrained embeddings only.

> **Note:** Requires the pretrained GloVe file in `embeddings/`. This file is not included in the submission due to its size (~1.6 GB).

### Step 4 — POS Tagger

```bash
python pos_tagger.py
```

Trains and evaluates an MLP POS tagger using the universal tagset (12 tags) with an 80/10/10 train/val/test split. Runs three experiments (SVD, Word2Vec, Pretrained) and reports accuracy, macro-F1, and a confusion matrix for the best model.

### Step 5 — Window Ablation (Optional)

```bash
python ablation_window.py
```

Tests context window sizes {0, 1, 2, 3} on the best embedding to study the effect of window size on POS tagging performance.

## Hyperparameters

### SVD Embeddings

| Parameter     | Value        | Justification                                          |
| ------------- | ------------ | ------------------------------------------------------ |
| Window size   | 5            | Captures local semantic context (Mikolov et al., 2013) |
| Embedding dim | 100          | Standard dimensionality for corpus of this size        |
| Weighting     | 1/d distance | Closer words contribute more to co-occurrence          |
| Min frequency | 5            | Reduces vocabulary sparsity                            |
| Transform     | PPMI         | Discards negative PMI values (noise)                   |

### Word2Vec (Skip-Gram)

| Parameter        | Value  | Justification                                        |
| ---------------- | ------ | ---------------------------------------------------- |
| Window size      | 5      | Matches SVD for fair comparison                      |
| Embedding dim    | 50     | Smaller dim works well with prediction-based methods |
| Negative samples | 5      | Standard choice (Mikolov et al., 2013)               |
| Subsampling      | t=1e-3 | Downsamples frequent words like "the", "of"          |
| Epochs           | 50     | Brown Corpus is small; more passes needed            |
| Learning rate    | 0.001  | Adam optimizer default                               |

### POS Tagger (MLP)

| Parameter         | Value | Justification                                   |
| ----------------- | ----- | ----------------------------------------------- |
| Context window    | 2     | 5-token input (2 left + target + 2 right)       |
| Hidden dim        | 256   | Sufficient capacity for 12-class classification |
| Dropout           | 0.3   | Regularization to prevent overfitting           |
| Epochs            | 15    | Early stopping via best validation F1           |
| Freeze embeddings | No    | Fine-tuning improves task-specific performance  |

## Main Results

### POS Tagging (Test Set)

| Embedding          | Accuracy | Macro-F1 |
| ------------------ | -------- | -------- |
| SVD (100d)         | 0.9563   | 0.9145   |
| Word2Vec (50d)     | 0.9555   | 0.9141   |
| Pretrained (100d)  | **0.9778**   | **0.9516**   |

> The pretrained GloVe embeddings significantly outperform corpus-trained embeddings, improving accuracy by ~2pp and macro-F1 by ~4pp. The confusion matrix for the best model is saved to `plots/`.

### Analogy Test (Top-5 Predictions)

All three embedding variants were evaluated on three analogies:

- **Paris : France :: Delhi : ?** — tests capital–country relationships
- **King : Man :: Queen : ?** — tests gender semantics
- **Swim : Swimming :: Run : ?** — tests morphological tense

Pretrained GloVe captures these relationships most reliably due to training on billions of tokens; SVD and Word2Vec on the Brown Corpus (~1M tokens) show partial success.

### Bias Check (Pretrained Only)

Cosine similarity of profession words against gendered terms (`man` vs `woman`) reveals gender bias baked into the pretrained embeddings, consistent with the findings of Bolukbasi et al. (2016).

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. [arXiv:1301.3781](https://arxiv.org/abs/1301.3781)
2. Levy, O., & Goldberg, Y. (2014). *Neural Word Embedding as Implicit Matrix Factorization*. NeurIPS.
3. Pennington, J., Socher, R., & Manning, C. D. (2014). *GloVe: Global Vectors for Word Representation*. [nlp.stanford.edu](https://nlp.stanford.edu/pubs/glove.pdf)
4. Bolukbasi, T., Chang, K.-W., Zou, J., Sadasivam, V., & Kalai, A. (2016). *Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings*. [arXiv:1607.06520](https://arxiv.org/abs/1607.06520)
5. Jurafsky, D., & Martin, J. H. (2024). *Speech and Language Processing* (3rd ed.), Chapter 6: Vector Semantics and Embeddings. [web.stanford.edu](https://web.stanford.edu/~jurafsky/slp3/6.pdf)
