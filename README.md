# Data Classification Using AI (Project 2)
**Author:** Muhammad Usman Ghani  
**Powered by:** DecodeLabs

## Overview
This repository contains a Supervised Learning machine learning pipeline built using Python and `scikit-learn`. The objective of this project is to successfully classify the Iris benchmark dataset using the K-Nearest Neighbors (KNN) algorithm, moving away from simple deterministic rules to algorithmic pattern recognition.

## Technical Architecture
* **Input Phase:** The dataset consists of 150 balanced samples. The raw data is normalized using a `StandardScaler` to ensure a mean of 0 and a variance of 1.
* **Process Phase:** The data undergoes an 80/20 train-test split (with randomized shuffling to remove order bias). The classification model is built using the K-Nearest Neighbors algorithm instantiated with K=5.
* **Output Validation:** To avoid the "Accuracy Mirage," the model's performance is not evaluated on simple accuracy. Instead, diagnostic validation is performed using a **Confusion Matrix** and the **F1 Score** (calculating the harmonic mean between precision and recall).

## Results
The model successfully categorized the testing set with a flawless F1 Score of `1.0000`, proving accurate pattern recognition and optimal algorithmic logic.
