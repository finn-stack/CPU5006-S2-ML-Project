# Source Code

This folder contains the Python source code used to load and preprocess the Fashion-MNIST dataset, train four machine learning models and evaluate their performance.

The code is separated into individual files to improve organisation, readability and maintenance.

## File Overview

### mainAI.py

This is the main file that controls the machine learning workflow.

Responsibilities:
- Run preprocessing, training and evaluation in the correct order.
- Display model information and results.
- Save trained models.
- Generate graphs for the scientific report.

### preprocessing.py

This file prepares the Fashion-MNIST dataset before model training.

Responsibilities:
- Load the Fashion-MNIST dataset.
- Inspect dataset dimensions and class labels.
- Display sample clothing images.
- Normalise pixel values from 0–255 to 0–1.
- Reshape images for traditional machine learning models and the CNN.
- Return the processed training and testing data.

### train_model.py

This file creates and trains the four classification models.

Models implemented:
- Logistic Regression
- Random Forest
- Support Vector Machine (LinearSVC)
- Convolutional Neural Network (CNN)

Responsibilities:
- Create and configure each model.
- Train models using the processed dataset.
- Record training times.
- Store trained models and CNN training history.
- Return the models for evaluation.

### evaluate_model.py

This file evaluates the performance of the trained models using the Fashion-MNIST test dataset.

Responsibilities:
- Generate predictions for all four models.
- Calculate classification accuracy.
- Produce precision, recall and F1-score reports.
- Generate confusion matrices.
- Compare model performance.
- Save evaluation results to a CSV file.

### utils.py

This file contains reusable functions that support the project.

Responsibilities:
- Display model information and training times.
- Save and load trained models.
- Generate predictions and retrieve prediction probabilities where supported.
- Create training and validation accuracy graphs.
- Generate model accuracy and training-time comparisons.
- Visualise CNN feature maps.
- Display confusion matrices and misclassified images.

## Project Workflow

The project follows these steps:

1. Load the Fashion-MNIST dataset using preprocessing.py.
2. Inspect, normalise and reshape the images.
3. Train all four classification models using train_model.py.
4. Display training information and save the models.
5. Evaluate model performance using evaluate_model.py.
6. Generate classification reports and confusion matrices.
7. Save the results and generate graphs using utils.py.

The complete workflow is controlled by mainAI.py.
