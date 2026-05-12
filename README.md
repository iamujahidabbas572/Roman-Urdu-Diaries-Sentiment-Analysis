# Roman Urdu Diary Sentiment Analysis

## Overview
This repository contains a machine learning pipeline for performing sentiment classification and temporal analysis on personal diary entries written in Roman Urdu. The project demonstrates an end-to-end natural language processing (NLP) workflow, from text preprocessing and custom embedding generation to classification and trend visualization.

## Features
- **Heuristic-based Semi-Supervised Labeling**: Automatically assigns `positive`, `negative`, or `neutral` sentiment labels to unlabeled diary entries based on a simulated rule-based approach using specific Roman Urdu keywords.
- **Text Preprocessing & Tokenization**: Cleans the text and tokenizes the Roman Urdu entries using NLTK.
- **Word2Vec Embeddings**: Trains a custom Word2Vec model on the diary tokens to capture semantic meaning and generates dense feature vectors for each entry.
- **Logistic Regression Classifier**: Uses the trained feature vectors to classify the sentiment of the diary entries.
- **Temporal Trend Visualization**: Plots the sentiment trend over time (based on chronological order) to analyze variations in mood.

## Project Structure
- `A3_semantic_Analysis.ipynb`: The main Jupyter Notebook containing the full NLP pipeline, including data loading, preprocessing, Word2Vec training, model building, and visualization.
- `train_data/`: Contains the training dataset consisting of personal diary entries in `.txt` format.
- `test_data/`: Contains the testing dataset.

## Setup and Usage
1. Clone this repository.
2. Ensure you have the required Python libraries installed:
   ```bash
   pip install pandas numpy matplotlib scikit-learn gensim nltk tqdm
   ```
3. Open `A3_semantic_Analysis.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
4. Run the notebook cells sequentially to process the text data, train the embeddings and classification model, and output the classification report and sentiment trend visualization.

## Data
The dataset included in the `train_data` and `test_data` directories contains multiple text files, where each file represents a personal diary entry written in Roman Urdu.
