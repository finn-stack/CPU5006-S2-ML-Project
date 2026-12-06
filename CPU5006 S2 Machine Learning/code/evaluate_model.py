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

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
#===========================================================
# Evaluation Function 
#===========================================================
# This function evaluates the performance of all
# traine ML models using the unseen, Fashion-MNIST test dataset.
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
    y_test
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
        #===========================================================
        # Confusion Matrix 
        #===========================================================
        # A confusion matrix is generated to identify where
        # classification errors occur between clothing
        # categories.
        #
        # This was chosen because accuracy alone does not
        # show which classes are being confused. The matrix
        # provides a more detailed understanding of models
        # behaviour and supports analysis of the results.
        print("\nConfusion Matrix:")
        print(
            confusion_matrix(
                y_test,
                model_predictions
            )
        )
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
        print("Comparison_table")
    #===========================================================
    # Save Results
    #===========================================================
    # Results are exported to a CSV file so they can
    # be reused within the report, presentation and
    # future analysis without rerunning the evaluation.
    Comparison_table.to.csv(
        "model_evaluation_resuts.csv",
        index=False
    )

    return comparison_table





