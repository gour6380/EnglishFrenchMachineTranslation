# English-French Machine Translation

> Notebook-based TensorFlow/Keras project that compares recurrent neural architectures for translating short English sentences into French.

![Python](https://img.shields.io/badge/Python-3-blue.svg)
![Framework](https://img.shields.io/badge/Framework-TensorFlow%20%7C%20Keras-orange.svg)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen.svg)
![License](https://img.shields.io/badge/License-Not%20specified-lightgrey.svg)

## Overview

This project implements an end-to-end neural machine translation workflow for English-to-French sentence translation. The core work lives in a Jupyter notebook that loads aligned sentence pairs, preprocesses them into tokenized and padded integer sequences, and trains several sequence models to generate French translations from English input.

The notebook was completed as part of the Udacity Artificial Intelligence Nanodegree machine translation project. Rather than presenting a single model in isolation, it compares multiple recurrent architectures and finishes with a stronger hybrid design that combines embeddings, bidirectional GRUs, and an encoder-decoder style sequence pipeline.

## Key Features

### Core Capabilities
- **Aligned text preprocessing**: Converts paired English and French sentences into padded integer sequences ready for sequence learning.
- **Architecture benchmarking**: Trains and compares five recurrent model variants within the same notebook workflow.
- **Translation decoding**: Converts model logits back into readable French predictions for qualitative inspection.

### Advanced Features
- **Hybrid final model**: Combines embeddings, bidirectional recurrent layers, batch normalization, and sequence decoding.
- **Notebook-based validation**: Includes helper checks for preprocessing functions and model output shapes through the bundled project tests.

## Problem Statement

Machine translation requires mapping one variable-length language sequence to another while preserving meaning, grammar, and word order. Even on a constrained dataset, the task is non-trivial because the model must learn cross-lingual sequence patterns rather than simple token replacement.

This project targets a compact instructional translation setting where the goal is to understand how different recurrent architectures affect translation quality on aligned sentence pairs.

## Objectives

- Build a preprocessing pipeline for aligned English and French text.
- Implement and compare several recurrent neural network architectures for translation.
- Produce sample French translations and identify the best-performing model from the notebook experiments.

## Results

The notebook records validation metrics for each major architecture. The best result comes from the final hybrid seq2seq model.

| Model | Best Validation Accuracy | Final Validation Loss |
|--------|--------------------------|-----------------------|
| Simple GRU RNN | 0.7012 | 1.0826 |
| Embedding + GRU | 0.7988 | 2.7589 |
| Bidirectional GRU | 0.7103 | 0.9213 |
| Encoder-Decoder GRU | 0.6893 | 1.0592 |
| Final Hybrid Model | 0.9360 | 0.4534 |

Interpretation:
- Best model/system: **Final hybrid model with embedding, bidirectional GRUs, and encoder-decoder structure**
- Main takeaway: **Adding learned embeddings and bidirectional sequence modeling substantially improved notebook validation performance**
- Limitation: **Metrics come from a notebook validation split, not a separate held-out test set**

## Demo / Outputs

This repository contains the actual project artifacts used to demonstrate the workflow:

- Notebook: `machine_translation.ipynb`
- Exported notebook report: `machine_translation.html`
- Model diagrams: `images/`
- Sample final-model prediction:
  - Input: `he saw a old yellow truck`
  - Predicted output: `il a vu un vieux camion jaune`

## Tech Stack

**Languages & Tools**
- Python
- Jupyter Notebook
- Git and GitHub

**Libraries / Frameworks**
- TensorFlow
- Keras
- NumPy
- nbconvert

## Project Structure

```text
EnglishFrenchMachineTranslation/
├── README.md
├── helper.py
├── project_tests.py
├── machine_translation.ipynb
├── machine_translation.html
├── data/
│   ├── small_vocab_en
│   └── small_vocab_fr
└── images/
    ├── bidirectional.png
    ├── embedding.png
    └── rnn.png
```

## File Guide

| File / Folder | Purpose |
|---------------|---------|
| `machine_translation.ipynb` | Main notebook for preprocessing, model building, training, and prediction |
| `machine_translation.html` | Exported HTML version of the completed notebook |
| `helper.py` | Loads the sentence-pair dataset from disk |
| `project_tests.py` | Provides validation checks for tokenization, padding, and model shapes |
| `data/` | English and French aligned sentence corpora |
| `images/` | Architecture reference diagrams used in the notebook |

## Dataset

- **Dataset name:** Udacity small English-French aligned translation corpus
- **Files:** `data/small_vocab_en`, `data/small_vocab_fr`
- **Size:** 137,860 lines in each file
- **Format:** One English sentence per line aligned with one French translation
- **Preprocessing state:** Lowercased and punctuation-separated before loading
- **Notebook-reported sequence stats:** Max English length = 15, max French length = 21
- **Notebook-reported vocabulary sizes after preprocessing:** English = 199, French = 344

## Methodology

1. Load aligned English and French sentence files.
2. Tokenize both languages into integer sequences.
3. Pad sequences to fixed lengths for batch training.
4. Reshape inputs depending on the model architecture.
5. Train and compare multiple recurrent architectures using notebook validation splits.
6. Decode model predictions back into French text for inspection.

## Architecture / Pipeline

```text
English Sentences -> Tokenization -> Padding -> Model-Specific Reshaping / Embedding
-> GRU-Based Sequence Model -> Softmax Over French Vocabulary -> Decoded French Output
```

The notebook compares these architectures:
- Simple GRU RNN
- Embedding + GRU
- Bidirectional GRU
- Encoder-Decoder GRU
- Final hybrid embedding + bidirectional encoder-decoder model

## Setup

### Prerequisites
- Python 3
- Jupyter Notebook
- TensorFlow / Keras
- NumPy

### Installation

```bash
pip3 install tensorflow keras numpy jupyter nbconvert
```

Apple Silicon note: if standard TensorFlow wheels are not suitable for your environment, use the TensorFlow packages appropriate for macOS and Metal acceleration.

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/gour6380/EnglishFrenchMachineTranslation.git
cd EnglishFrenchMachineTranslation
```

### 2. Install dependencies

```bash
pip3 install tensorflow keras numpy jupyter nbconvert
```

### 3. Open the notebook

```bash
jupyter notebook machine_translation.ipynb
```

### 4. Run the workflow

Run the notebook cells in order to:
- inspect the dataset,
- preprocess the text,
- train the model variants,
- and view sample translations.

### 5. Export the notebook to HTML (optional)

```bash
jupyter nbconvert machine_translation.ipynb --to html
```

## Expected Outcome

After running the notebook, you should expect:

- dataset statistics and vocabulary summaries,
- training logs for the recurrent model variants,
- qualitative English-to-French translation samples,
- and an HTML export of the notebook if `nbconvert` is used.

### Outcome Files Produced

| File / Folder | What It Contains | Why It Matters |
|---------------|------------------|----------------|
| `machine_translation.ipynb` | Full experiment workflow and outputs | Main project artifact and reproducible notebook |
| `machine_translation.html` | Static exported notebook report | Easy sharing and review without opening Jupyter |
| `data/small_vocab_en` | English source sentences | Input side of the aligned corpus |
| `data/small_vocab_fr` | French target sentences | Ground-truth translations |
| `images/` | Architecture figures referenced in the notebook | Supports model explanation |

## Performance / Evaluation

- **Corpus size:** 137,860 aligned sentence pairs per language file
- **Notebook preprocessing lengths:** English max length = 15, French max length = 21
- **Final model size:** 676,697 parameters
- **Best recorded validation accuracy:** 0.9360
- **Final recorded validation loss for best model:** 0.4534

These numbers reflect the notebook's internal validation split and should be interpreted as instructional project metrics rather than production-grade evaluation.

## Testing / Validation

Validation in this project is notebook-driven:

- `project_tests.py` checks tokenization behavior, padding behavior, and model output shapes.
- The notebook uses these tests while implementing the required functions and architectures.
- There is no separate standalone test suite or CI configuration in the repository.

## Example Use Cases

- Compare how different recurrent architectures perform on the same translation task.
- Study a compact seq2seq machine translation pipeline in TensorFlow/Keras.
- Demonstrate notebook-based deep learning experimentation for portfolio or coursework review.

## Challenges and Learnings

- **Biggest challenge:** Learning sequence mappings between two languages with variable-length inputs and outputs.
- **What improved results:** Combining embeddings with bidirectional recurrent layers and sequence decoding.
- **Key learning:** Architecture choice had a major effect on translation quality even on a simplified bilingual dataset.

## Limitations

- Evaluation uses a validation split inside the notebook instead of a dedicated held-out test set.
- The project is notebook-centric and does not include standalone training or inference scripts.
- The dataset is small and simplified, so it does not represent full-scale real-world machine translation.

## Future Improvements

- Add a proper train/validation/test split and report held-out metrics.
- Track BLEU or sequence-level translation metrics in addition to token accuracy.
- Save model checkpoints and add reusable inference utilities.
- Compare the recurrent models against attention-based or transformer baselines.
- Add a pinned dependency file for easier reproduction.

## Acknowledgements

- Udacity Artificial Intelligence Nanodegree
- TensorFlow and Keras

## License

No license file has been added to this repository yet.
