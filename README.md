# Roman Urdu Diaries Sentiment Analysis

This repository contains Assignment 3 for the NLP course, focusing on sentiment classification and temporal sentiment analysis of daily diary entries written in Roman Urdu.

## Overview
The goal of this assignment is to process unstructured diary entries (provided as text files) and build a pipeline to analyze their sentiment over time. The project incorporates several core natural language processing techniques, including data preprocessing, heuristic-based labeling, custom word embeddings, and machine learning classification.

## Features
* **Data Ingestion**: Programmatic loading of multiple `.txt` files containing Roman Urdu text.
* **Semi-supervised Labeling**: Uses keyword heuristics (e.g., 'acha', 'khushi', 'bura', 'thak') to automatically label unstructured entries as `positive`, `negative`, or `neutral`.
* **Text Preprocessing**: Tokenization and text cleaning using NLTK and Regex.
* **Word Embeddings**: Training a custom **Word2Vec** model from scratch on the tokenized diaries to generate feature vectors for machine learning.
* **Sentiment Classification**: Supervised training using **Logistic Regression** to classify diary entries based on the aggregated Word2Vec embeddings.
* **Temporal Trend Visualization**: Generates a timeline plot tracking the user's emotional state (sentiment trends) over chronological "fake dates" or entry IDs.

## File Structure
- `A3_semantic_Analysis.ipynb`: The main Jupyter Notebook containing the end-to-end pipeline (Data Loading, Preprocessing, Word2Vec Training, Classification, and Visualization).
- `train_data/`: Directory containing Roman Urdu diary `.txt` files (e.g., 100_Day11.txt, etc.) used to build and train the models.
- `test_data/`: Directory containing further diary `.txt` files for evaluation purposes.

## Requirements
To run the notebook locally, you need Python 3 installed along with the following libraries:
- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `gensim`
- `nltk`
- `tqdm`

You can install these dependencies using:
```bash
pip install numpy pandas matplotlib scikit-learn gensim nltk tqdm
```

## How to Run
1. Clone the repository to your local machine.
2. Ensure you have the required datasets in the `train_data/` and `test_data/` folders within the same directory.
3. If running locally, you may need to modify the folder paths in the Jupyter Notebook (e.g., changing `diary_folder = '/content/drive/My Drive/dl dataset/train_data'` to `'./train_data'`).
4. Execute the cells in `A3_semantic_Analysis.ipynb` chronologically.
