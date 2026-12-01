# Processed Data
This folder contains datasets that have been prepared for machine learning experiments.

## Typical Processing Steps
- Dataset validation
- Image normalisation
- Pixel value scaling
- Image reshaping
- Label encoding
- Feature extraction (if required)
- Training and testing splits
- Data formatting for machine learning models

## Example Files
- X_train.csv
- X_test.csv
- y_train.csv
- y_test.csv

Alternatively, depending on the implementation:

- X_train.npy
- X_test.npy
- y_train.npy
- y_test.npy

## Purpose
Files stored in this directory should be ready for direct use by machine learning models and evaluation scripts.

The processed data should be generated from the original dataset while preserving data integrity and reproducibility.

Do not manually edit processed files unless documenting the changes made. All preprocessing steps should be implemented within the project's source code or notebooks to ensure experiments can be reproduced consistently.
