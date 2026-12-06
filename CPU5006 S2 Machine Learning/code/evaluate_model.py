# ==================================================
# Imports
# ==================================================
# Evaluation metrics used to measure and compare
# the performance of machine learning models.
from sklearn.metrics import (
accuracy_score,
precision_score,
recall_score,
f1_score,
classification_report,
confusion_matrix
)
# Matplotlib is used to create graphs and visual
# representations of model performance.
import matplotlib.pyplot as plt
# Seaborn is used to generate clear and informative
# confusion matrix heatmaps.
import seaborn as sns
# NumPy is used for numerical operations and CNN
# prediction processing.
import numpy as np
# Pandas is used to organise evaluation metrics
# into tables for result comparison.
import pandas as pd

# ==================================================
# Generate Predictions
# ==================================================
# Each trained model is used to classify the unseen
# test dataset.
#
# The resulting predictions are compared against the
# true labels (y_test) during evaluation.

# Generate Logistic Regression predictions using
# the flattened test dataset.
logistic_predictions = models["models"]["logistic_regression"].predict(
    X_test_flat
)
# Select the trained Random Forest model and use it
# to predict clothing categories for the test images.
#
# Like Logistic Regression, Random Forest expects
# flattened image data rather than image matrices.
random_forest_predictions = models["models"]["random_forest"].predict(
    X_test_flat
)
# Select the trained Support Vector Machine model
# and generate predictions for the test dataset.
#
# The SVM model was also trained using flattened
# image data and therefore receives X_test_flat.
svm_predictions = models["models"]["svm"].predict(
    X_test_flat
)
# Generate CNN predictions using image-shaped test
# data. np.argmax() converts probability outputs
# into class labels.
cnn_predictions = np.argmax(
    models["models"]["cnn"].predict(
        X_test_cnn,
        verbose=0
    ),
    axis=1
)

# ==================================================
# Calculate Accuracy Scores
# ==================================================
# Accuracy measures the percentage of predictions
# that were classified correctly.

# Logistic Regression accuracy
logistic_accuracy = accuracy_score(
    y_test,
    logistic_predictions
)
# Random Forest accuracy
random_forest_accuracy = accuracy_score(
    y_test,
    random_forest_predictions
)
# Support Vector Machine accuracy
svm_accuracy = accuracy_score(
    y_test,
    svm_predictions
)
# CNN accuracy
cnn_accuracy = accuracy_score(
    y_test,
    cnn_predictions
)

Precision

Recall

F1 Score

Classification Report

Confusion Matrix

Compare Models

Save Results
