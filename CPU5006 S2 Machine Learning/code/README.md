# Source Code

This folder contains the Python source code used to load the Fashion-MNIST dataset, prepare the data, train machine learning models, and evaluate their performance. The code has been separated into individual files to improve organisation, maintainability, and readability.


# File Overview
## mainAI.py
This is the main entry point of the project. It coordinates the overall machine learning workflow by calling the preprocessing, training and evaluation components in the correct order.

Responsibilities:
- Initialise the project.
- Load project modules and configuration settings.
- Coordinate the execution of the machine learning workflow.
- Control the order of processing steps.
- Manage communication between project components.
- Compare model performance results.
- Display and save final outputs and reports.

## preprocessing.py
This file is responsible for preparing the dataset before machine learning models are trained.
Responsibilities:

- Load the Fashion-MNIST dataset.
- Inspect dataset dimensions and contents.
- Normalise pixel values.
- Prepare training and testing data.
- Perform any additional preprocessing required by the models.

## train_model.py
This file contains the implementation of the machine learning models used within the project.
Responsibilities:

- Create machine learning models.
- Train models using the processed dataset.
- Store trained model objects.
- Compare multiple algorithms where appropriate.

Possible models include:
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- Neural Network

## evaluate_model.py
This file evaluates the performance of the trained machine learning models.
Responsibilities:

- Generate predictions.
- Calculate evaluation metrics.
- Produce classification reports.
- Generate confusion matrices.
- Compare model performance.

Evaluation metrics may include:
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## utils.py 
If wanted this file contains helper functions that may be reused throughout the project.
Typical responsibilities:

- Data display functions.
- Graph generation.
- Result formatting.
- Common utility functions used across multiple files.

If no reusable helper functions are required, this file may be omitted from the project.



## Workflow
The typical execution flow of the project is:

1. Load the dataset in preprocessing.py.
2. Prepare and normalise the data.
3. Train machine learning models using train_model.py.
4. Evaluate model performance using evaluate_model.py.
5. Present results through visualisations and performance metrics.
