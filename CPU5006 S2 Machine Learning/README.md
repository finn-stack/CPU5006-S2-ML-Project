# CPU5006 S2 Machine Learning Research Project

## Module
CPU5006 - Artificial Intelligence

## Student
Finnley Sheridan-Smith

Individual submission.

## Project Overview

This repository contains the source code, experimental results, figures and documentation for the CPU5006 S2 Machine Learning research project.

The project investigates image classification using Fashion-MNIST and compares traditional machine learning models with a Convolutional Neural Network (CNN).

The findings were presented in a scientific research paper and individual conference presentation.

## Research Topic

**Fashion-MNIST Image Classification**

Fashion-MNIST contains grayscale images of clothing items. The project investigates how accurately different machine learning models can classify these images, particularly when clothing categories look similar.

## Research Question

How well can Logistic Regression, Random Forest, Support Vector Machine (SVM) and Convolutional Neural Network (CNN) models classify Fashion-MNIST images, and which achieves the highest accuracy?

## Hypothesis

The CNN was expected to achieve the highest classification accuracy because it can learn patterns and features within images.

The experimental results supported this hypothesis, with the CNN achieving 91.07% accuracy.

## Project Objectives

1. Investigate the problem of clothing image classification.
2. Prepare the Fashion-MNIST dataset for training.
3. Implement and train four classification models.
4. Evaluate performance using multiple metrics.
5. Compare the results and identify the best-performing model.

## Dataset

**Fashion-MNIST Dataset**

Dataset Information:

- 70,000 grayscale images
- 10 clothing categories
- 28 × 28 pixel images
- 60,000 training samples
- 10,000 testing samples

### Clothing Categories

- T-shirt/Top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle Boot

### Dataset Source

[Fashion-MNIST Dataset - Zalando Research](https://github.com/zalandoresearch/fashion-mnist)

### Dataset Access

The dataset is loaded directly using the TensorFlow/Keras dataset API rather than being stored in the repository.

## Machine Learning Models

Four classification models were implemented and evaluated.

### Logistic Regression

A simple classification model used as a baseline for comparing the other algorithms.

### Random Forest

A model that combines multiple decision trees to make predictions.

### Support Vector Machine (SVM)

A classification model that finds boundaries between different clothing categories.

The final implementation uses LinearSVC to improve training efficiency.

### Convolutional Neural Network (CNN)

A deep learning model designed for image classification. It uses convolutional layers to learn patterns and features within images.

## Data Preparation

The following preprocessing steps were completed:

- Dataset loading and inspection.
- Visualisation of sample clothing images.
- Pixel normalisation from 0–255 to 0–1.
- Flattening images into 784 features for traditional machine learning models.
- Reshaping images into 28 × 28 × 1 arrays for the CNN.
- Preparation of training and testing data.

## Evaluation Metrics

All four models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices
- Classification reports

Training times were also recorded to compare computational efficiency.

## Experimental Results

The following classification accuracies were recorded:

| Model | Accuracy |
|---|---:|
| Logistic Regression | 84.31% |
| Random Forest | 87.64% |
| Support Vector Machine | 84.02% |
| CNN | 91.07% |

The CNN achieved the highest classification accuracy, followed by Random Forest.

The results also showed that similar-looking clothing categories, particularly shirts, pullovers and coats, remained difficult to classify correctly.

## Generated Outputs

### Model Evaluation

- Classification reports.
- Confusion matrices.
- Model accuracy comparison table.
- CSV file containing evaluation results.
- Saved trained models.

### Visualisations

- Sample Fashion-MNIST images.
- CNN training and validation accuracy curves.
- Model accuracy comparison graph.
- Training time comparison graph.
- CNN confusion matrix.
- CNN feature maps.
- Examples of incorrectly classified images.

## Project Structure

### Source Code

The `code` folder contains:

- `mainAI.py` - Controls the complete workflow.
- `preprocessing.py` - Loads and prepares the dataset.
- `train_model.py` - Trains the four classification models.
- `evaluate_model.py` - Evaluates model performance.
- `utils.py` - Provides model-saving and graphing functions.
- `README.md` - Explains the source code.

### Supporting Files

- `requirements.txt` - Lists the required Python libraries.
- Dataset documentation.
- Experimental results and figures.
- Scientific research paper and supporting documentation.

## Project Status

| Component | Status |
|---|---|
| Research Topic | Completed |
| Dataset Selection | Completed |
| Research Question | Completed |
| Literature Review | Completed |
| Data Preprocessing | Completed |
| Model Training | Completed |
| Model Evaluation | Completed |
| Results and Visualisations | Completed |
| Scientific Research Paper | Completed |
| Conference Presentation | Completed |

## Module Assessment Deliverables

- Machine Learning Scientific Research Paper.
- Python Source Code Repository.
- Experimental Results and Visualisations.
- Individual Conference Presentation.
- Supporting Documentation.
