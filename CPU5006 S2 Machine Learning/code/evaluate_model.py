#===========================================================
# Imports 
#===========================================================
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
#===========================================================
# Evaluation Function 
#===========================================================
def evaluate_models(
    models,
    X_test_flat,
    x_test_cnn,   
    y_test
):
#===========================================================
# Generate Predictions 
#===========================================================
    predictions = {}

    predictions["Logistic Regression"] = (
        models["models"]["logistic_regression"].predict(X_test_flat)
    )

    predictions["Random Forest"] = (
        models["models"]["random_forest"].predict(X_test_flat)
    )

    predictions["SVM"] = (
        models["models"]["svm"].predict(X_test_flat)
    )
    
    predictions["CNN"] = np.argmax(
        models["models"]["cnn"].predict(
            X_test_cnn,
            verbose=0
        ),
        axis=1
    )
#===========================================================
# Accuracy 
#===========================================================
#===========================================================
# Classification Report 
#===========================================================
#===========================================================
# Confusion Matrix 
#===========================================================
#===========================================================
# Compare Models 
#===========================================================
#===========================================================
# Save Results
#===========================================================
