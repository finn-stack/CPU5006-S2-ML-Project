# ==================================================
# Generative AI Declaration
# ==================================================
# Generative AI tools (DeepSeek and Gemini) were used to 
# assist with formatting, structuring the code and debugging.
# No AI was used to generate the code itself. 
# All AI-generated content was reviewed and edited by me and 
# all data analysis, interpretations and discussions are my own work.

# ==================================================
# External Source References
# ==================================================
# The following resources were used to understand model 
# evaluation metrics and the generation of the report figures:
#
# 1. Scikit-Learn Documentation (Classification Report): 
#    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
# 2. Scikit-Learn Documentation (Confusion Matrix): 
#    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
# 3. GeeksforGeeks (Confusion Matrix in ML): 
#    https://www.geeksforgeeks.org/confusion-matrix-machine-learning/

#===========================================================
# Imports 
#===========================================================
# The evaluation function measures the performance
# of all trained models using the test dataset.
#
# A separate evaluation stage was chosen to keep
# training and testing activities independent,
# improving readability and maintainability.
import numpy as np
import pandas as pd
from utils import plot_confusion_matrix, plot_misclassifications

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
#===========================================================
# Evaluation Function 
#===========================================================
# This function evaluates the performance of all
# trained ML models using the unseen, Fashion-MNIST test dataset.
#
# A separate evaluation function was chosen to keep
# model training and model testing independent,
# improving code organisation, readability and
# maintainability.
#
# The evaluation results are used to compare model performance
def evaluate_models(
    models,
    X_test_flat,
    X_test_cnn,   
    y_test,
    class_names
):
    #===========================================================
    # Generate Predictions 
    #===========================================================
    # Predictions are generated using the unseen test
    # dataset. This approach allows model performance
    # to be measured on data that was not used during
    # training, providing a fair evaluation.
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
    # Accuracy is calculated for each model to determine
    # the proportion of correct classifications.
    #
    # This metric was selected as a simple and widely
    # recognised method for comparing overall model
    # performance.
    results = []

    for model_name, model_predictions in predictions.items():

        accuracy = accuracy_score(
            y_test,
            model_predictions
        )

        results.append({
            "Model": model_name,
            "Accuracy": accuracy
        })

        print(f"\n{model_name}")
        print(f"Accuracy: {accuracy:.4f}")
        #===========================================================
        # Classification Report 
        #===========================================================
        # The classification report provides precision,
        # recall and F1-score values for each clothing
        # category.
        #
        # This was chosen because it provides a more detailed
        # evaluation than accuracy alone and highlights
        # strengths and weaknesses across individual classes.
        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                model_predictions
            )
        )
        
        # ==================================================
        # Confusion Matrix 
        # ==================================================
        # A confusion matrix is generated to identify where
        # classification errors occur between clothing
        # categories.
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, model_predictions)
        print(cm)
        
        # Generate the graphs for the CNN only
        if model_name.lower() == "cnn":
            plot_confusion_matrix(cm, class_names)
            plot_misclassifications(X_test_cnn, y_test, model_predictions, class_names)
            
    #===========================================================
    # Compare Models 
    #===========================================================
    # Evaluation results are stored in a comparison table
    # to enable direct comparison between all machine
    # learning models used within the project.
    #
    # This supports identification of the strongest
    # performing model.
    
    comparison_table = pd.DataFrame(results)

    print ("\nModel Comparison")
    print(comparison_table)
    #===========================================================
    # Save Results
    #===========================================================
    # Results are exported to a CSV file so they can
    # be reused within the report, presentation and
    # future analysis without rerunning the evaluation.
    comparison_table.to_csv(
        "model_evaluation_results.csv",
        index=False
    )

    return comparison_table



