# CPU5006 S2 Machine Learning Research Project
## Module
CPU5006 - Artificial Intelligence

## Team Members
- Finnley Sheridan-Smith
- Steven
- Rohit
- Haydar

## Project Overview
This repository contains all materials relating to the CPU5006 Machine Learning research project, including datasets, source code, experimental results, figures, documentation, and supporting artefacts.

The project aims to investigate a machine learning research question, develop and evaluate multiple machine learning models, and present the findings through a scientific research paper and conference presentation.

## Research Topic
Fashion-MNIST Image Classification
Fashion-MNIST is a computer vision dataset consisting of grayscale images representing different categories of clothing items. This project investigates how effectively machine learning algorithms can classify clothing images and compares the performance of traditional machine learning techniques with deep learning approaches.

## Research Question
How does the performance of Logistic Regression, Random Forest, Support Vector Machine (SVM), and Convolutional Neural Network (CNN) models compare when classifying Fashion-MNIST images?

## Hypothesis
It is expected that the Convolutional Neural Network (CNN) will achieve the highest classification accuracy due to its ability to automatically learn complex image features, while traditional machine learning models will show lower but competitive performance.

## Project Objectives
- Investigate the problem of image classification.
- Explore existing machine learning approaches for image recognition.
- Build and train multiple machine learning models.
- Evaluate model performance using standard evaluation metrics.
- Compare classification results across different algorithms.
- Identify strengths and weaknesses of each model.
- Determine the most suitable algorithm for the Fashion-MNIST dataset.

## Dataset
## Fashion-MNIST Dataset
## Dataset Information:

- 70,000 grayscale images
- 10 clothing categories
- 28 × 28 pixel images
- 60,000 training samples
- 10,000 testing samples

## Clothing Categories
- T-Shirt/Top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle Boot

## Dataset 
Fashion-MNIST 

### Dataset Source 
Fashion-MNIST Dataset (Zalando Research) https://github.com/zalandoresearch/fashion-mnist 

### Dataset Access 
The dataset is accessed directly using the TensorFlow/Keras dataset API rather than being stored within this repository.

python:

from tensorflow.keras.datasets import fashion_mnist
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

## Machine Learning Models
The following algorithms will be implemented and evaluated:

## Logistic Regression
A baseline machine learning classifier.

## Random Forest
An ensemble learning algorithm based on decision trees.

## Support Vector Machine (SVM)
A supervised machine learning model designed for classification tasks.

## Convolutional Neural Network (CNN)
A deep learning architecture specifically designed for image processing and computer vision tasks.

## Data Preparation
The dataset may undergo the following preprocessing steps:

- Dataset exploration
- Class distribution analysis
- Image normalisation
- Pixel value scaling
- Data reshaping
- Feature extraction (where applicable)
- Training and testing split validation

## Evaluation Metrics
### Models will be compared using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### Additional Evaluation
- Training Time
- Prediction Time
- Classification Reports
- Per-Class Performance Analysis

## Expected Outputs
### Model Evaluation
- Classification Reports
- Confusion Matrices
- Performance Comparison Tables
- Final Model Rankings
  
### Visualisations
- Sample Dataset Images
- Class Distribution Charts
- Confusion Matrix Heatmaps
- Accuracy Comparison Graphs
- Training and Validation Curves (CNN)

## Project Status
- Component	Status
- Research Topic	Proposed
- Dataset	Selected
- Research Question	Proposed
- Algorithms	Proposed
- Literature Review	Pending
- Implementation	Pending
- Evaluation	Pending
- Final Report	Pending

## Module Assessment Deliverables
- Machine Learning Research Paper
- Experimental Results
- Source Code Repository
- Conference-Style Presentation
- Supporting Documentation
