# Classification of "Movies" Dataset Using Random Forest

This repository features an end-to-end data science and machine learning pipeline engineered to classify movies into structural performance categories. By extracting trends from financial markers, production scopes, and structural metadata, the project builds an optimized **Random Forest Classifier** to accurately forecast movie outcomes while exploring core machine learning concepts like model stability and reproducibility.

## Project Overview
Predicting movie success is a complex challenge within the entertainment analytics sector due to volatile audience preferences and high financial stakes. This project implements a structured workflow using Python's data stack to download raw Kaggle datasets programmatically, clean non-standard text artifacts, engineer numeric attributes, scale complex inputs, and analyze classification consistency through controlled state behavior (`random_state`).

## Data & Machine Learning Pipeline

### 1. Programmatic Ingestion & Setup
- Integrates the `opendatasets` library to securely download raw source datasets directly from Kaggle pipelines.
- Standardizes ingestion using `pandas` DataFrames to preserve multi-indexed metadata fields.

### 2. Data Cleaning & Feature Engineering
- **Handling Missing Values:** Sanitizes empty rows and replaces missing metrics within critical continuous vectors.
- **Categorical Processing & Pruning:** Drop high-cardinality metadata blocks to combat model dimensionality bloat and isolates predictive indicators.
- **Target Profiling:** Extracts and formats discrete multi-class target labels reflecting overall film success or structural classification.

### 3. Model Training & Configuration
- Implements a **Random Forest Classifier** utilizing an ensemble of decision trees to evaluate tabular movie metadata.
- Evaluates the model using dynamic train-test validation splits to stress-test generalization capabilities on unseen data.

### 4. Reproducibility Experimentation (`random_state`)
The project features a comparative empirical study demonstrating how uncontrolled randomness impacts accuracy measurements across execution loops:
- **Run 1 (No Seed / Stochastic):** Achieved an accuracy score of **71.81%**.
- **Run 2 (No Seed / Stochastic):** Achieved an accuracy score of **72.67%** (despite having identical codebase configurations).

> **Core Metric Takeaway:** Without assigning a fixed `random_state`, data partitions shuffle differently during every execution loop. Incorporating `random_state=42` guarantees exact data cross-validation splits, reproducible debugging, and baseline evaluation fairness.

## Tech Stack & Requirements
- **Language:** Python
- **API Tooling:** `opendatasets` (Kaggle Integration API)
- **Data Manipulation:** `pandas`, `numpy`
- **Machine Learning Architecture:** `scikit-learn` (`RandomForestClassifier`, `train_test_split`, `accuracy_score`, `confusion_matrix`)
- **Development Environment:** Google Colab / Jupyter Notebooks
