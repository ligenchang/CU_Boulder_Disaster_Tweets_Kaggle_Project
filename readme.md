# Disaster Tweets Classification with BiLSTM and BiGRU

## Project Overview

This project builds neural network models to classify tweets as disaster-related or non-disaster using bidirectional LSTM and GRU architectures. It addresses the ambiguity of short, informal text where disaster-related keywords may appear in casual contexts.

## Dataset

- **Source**: Kaggle - Natural Language Processing with Disaster Tweets
- **Training Set**: 7,613 tweets (43% disaster, 57% non-disaster)
- **Test Set**: 3,263 tweets
- **Features**: Tweet ID, text, keyword, location, target label

## Model Performance

| Model | Validation Accuracy | ROC AUC | Precision (Disaster) | Recall (Disaster) |
|-------|-------|---------|----------|-----------|
| BiLSTM | 82% | 0.8821 | 81% | 77% |
| BiGRU | 82% | 0.8831 | 84% | 72% |

## Architecture

Both models use:
- **Embedding Layer**: Pre-trained GloVe vectors (100-dim, 76.39% coverage)
- **Output**: Sigmoid classification (binary)

## Data Pipeline

1. **Text Cleaning**: Remove URLs, expand contractions, split hashtags, normalize whitespace
2. **Vocabulary Building**: 20,000 most frequent words with PAD and UNK tokens
3. **Encoding**: Convert text to fixed-length sequences (max_len=32)
4. **Train Data Split**: 80-20 stratified split + 3,263 test samples

## Key Findings

**What Helped**:
- Pre-trained GloVe embeddings provided semantic transfer learning
- Bidirectional processing captured full context for ambiguous terms
- Early stopping + learning rate scheduling prevented overfitting
- Stratified splitting maintained class balance

**What Didn't Help**:
- Aggressive preprocessing (removing numbers lost disaster severity signals) won't help on thre result
- GPU acceleration on MPS backend is super slow


