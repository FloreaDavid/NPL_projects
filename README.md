#  Analysis with Clustering and Transformers  

## Overview  
This project explores different approaches for analyzing and grouping user reviews/feedback using **Natural Language Processing (NLP)**.  
The goal was to experiment with both **supervised fine-tuning of transformers** and **unsupervised clustering/topic modeling** to better understand how text data can be structured and interpreted.  

## Main Components  

### 1. Fine-Tuning DistilBERT on IMDB Reviews  
- Used the `imdb` dataset from Hugging Face.  
- Preprocessed text with a **DistilBERT tokenizer**.  
- Fine-tuned a **DistilBERT sequence classification model** for **binary sentiment analysis** (positive/negative).  
- Used Hugging Face `Trainer` API for training & evaluation.  
- Built a **sentiment-analysis pipeline** to predict unseen examples.  

### 2. Sentence Embeddings + KMeans Clustering  
- Generated embeddings with **SentenceTransformers (`all-MiniLM-L6-v2`)**.  
- Applied **KMeans clustering** on embeddings.  
- Reduced dimensionality with **PCA** for visualization.  
- Inspected cluster contents by sampling reviews and running them through the fine-tuned classifier.  

### 3. Text Feedback Clustering with TF-IDF + KMeans (`feedbackKMeans.ipynb`)  
- Dataset: `yelp_review_full`.  
- Preprocessed reviews with **SpaCy** (lemmatization, stopword/punctuation removal).  
- Extracted features with **TF-IDF (ngrams)**.  
- Reduced dimensions with **TruncatedSVD**.  
- Applied **KMeans** clustering for topic separation.  

### 4. Sentence Embeddings + HDBSCAN (`feedbackHDBSCAN.ipynb`)  
- Used `SentenceTransformers` embeddings for Yelp reviews.  
- Applied **HDBSCAN**, a density-based clustering method that automatically detects the number of clusters.  
- Compared with **KMeans** on normalized embeddings.  
- Evaluated cluster quality with **silhouette scores**.  
- Visualized results using **PCA scatter plots**.  

### 5. Topic Modeling with BERTopic (`feedbackBERTopic.ipynb`)  
- Combined **SentenceTransformers embeddings** with **BERTopic**.  
- Preprocessed reviews (lemmatization, n-gram filtering).  
- Extracted and visualized **topics** automatically from Yelp reviews.  
- Produced **interactive plots** (topic distribution, bar charts).  

## Tech Stack  
- **Python**  
- **PyTorch**, **Hugging Face Transformers**, **SentenceTransformers**  
- **Scikit-learn** (KMeans, PCA, SVD, silhouette score)  
- **SpaCy** for NLP preprocessing  
- **BERTopic**, **HDBSCAN** for advanced topic modeling  
- **Matplotlib** for visualization  
