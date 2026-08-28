# NLP Theory Assignment I — Sentiment Analysis of Movie Reviews

**UCS3564 — Natural Language Processing**
Sri Sivasubramaniya Nadar College of Engineering, Kalavakkam
Department of Computer Science and Engineering | Regulations R2024

**Authors:** Rhea Sankar (3122245001123), Rohan Amudhala (3122245001124)

## Overview
  
This repository contains an end-to-end NLP pipeline built around the **NLTK Movie Reviews corpus** (2,000 documents, balanced positive/negative sentiment). The same dataset is carried through every stage — dataset analysis, text normalization, n-gram language modelling, POS tagging, syntactic parsing, lexical semantics, and vector semantics — so each stage's output feeds the next.

All experiments use a fixed random seed (`42`) for reproducibility. The pipeline is implemented as a single Google Colab notebook (`NLPTheory.ipynb`), organized into 20 cells corresponding to the report's sections.
   
## Pipeline Stages

| Stage | Description | Key Classes |
|---|---|---|
| I | Dataset identification, class balance, 70/15/15 stratified split | — |
| II | Tokenization, stopword removal, Porter stemming, WordNet lemmatization, vocabulary cutoff | `TextNormalizer` |
| III | Unigram/bigram/trigram language models with Laplace, add-$k$, and Kneser-Ney smoothing; perplexity evaluation | `NGramLanguageModel` |
| IV | HMM POS tagger with Viterbi decoding vs. Most-Frequent-Tag baseline, comparison against spaCy | `HMMTagger`, `ImprovedHMMTagger`, `MostFrequentTagTagger` |
| V | Domain CFG → CNF conversion → CKY parsing; spaCy dependency parsing and SVO extraction | `SimpleCKYParser` |
| VI | WordNet sense/hypernym/hyponym/antonym analysis; Lesk word-sense disambiguation | — |
| VII | TF-IDF, co-occurrence, PPMI, and Word2Vec (skip-gram) vector representations with nearest-neighbour comparison | — |
| — | Edge case handling (empty input, punctuation, mixed case, duplicates, non-ASCII, truncation) | `EdgeCaseHandler` |

## Repository Structure

```
.
├── NLPTheory.ipynb              # Main executed Colab notebook (all cells run, outputs retained)
├── report/
│   ├── UCS3564_A1_123_124.tex   # LaTeX source of the assignment report
│   ├── perplexity_analysis.png  # Stage III figure (perplexity comparison + add-k tuning curve)
│   └── vector_semantics_comparison.png  # Stage VII figure (TF-IDF/co-occurrence/PPMI heatmaps + dimensionality chart)
├── requirements.txt
└── README.md
```

## Setup and Usage

### 1. Clone the repository

```bash
git clone https://github.com/rh44a1/NLP-Theory-Assignment.git
cd NLP-Theory-Assignment
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. Download required NLTK data

The first notebook cell handles this automatically, but it can also be run standalone:

```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('universal_tagset')
nltk.download('treebank')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('movie_reviews')    
```

### 4. Run the notebook

Open `NLPTheory.ipynb` in Google Colab or Jupyter and run all cells top to bottom. Each stage prints its own summary tables directly to output, and Stages III and VII additionally save figures (`perplexity_analysis.png`, `vector_semantics_comparison.png`) used in the report.

## Reproducibility Notes

- Random seed `42` is fixed for NumPy and all stratified train/validation/test splits.
- Vocabulary cutoff (`MIN_FREQ = 2`), co-occurrence context window (`= 3`), Kneser-Ney discount (`= 0.75`), and add-$k$ sweep values (`0.1`–`1.0`) are centralized as configuration constants near the top of their respective cells.
- The Stage VII co-occurrence/PPMI vocabulary builder explicitly guarantees the five nearest-neighbour query words (`good`, `bad`, `great`, `film`, `movie`) a slot in the top-50 vocabulary, rather than relying solely on raw frequency ranking — this was a fix applied after an earlier run in which none of the five words were covered.

## Known Limitations (see report for full discussion)

- **CKY parsing:** all three test sentences fail to parse because the CNF grammar lacks a `VP → V ADJ` rule and is missing some terminal vocabulary (e.g. `saw`, `director`). Documented as an identified gap rather than patched with fabricated output.
- **Lesk WSD evaluation:** run on 6 hand-labelled sentences (assignment brief specifies 20); accuracy was 0/6. Flagged for expansion before final submission.
- **Trigram generation:** produces no output due to trigram sparsity at this corpus scale (1,400 training documents).

## Dependencies

See `requirements.txt`. Core libraries: `nltk`, `scikit-learn`, `gensim`, `spacy`, `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`, `wordcloud`.

## License

Submitted as coursework for UCS3564 (Natural Language Processing), SSN College of Engineering. Not licensed for external reuse.
