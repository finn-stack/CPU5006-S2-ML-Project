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
        comparison_table = pd.DataFrame(results)

        print ("\nModel Comparison")
        print("Comparison_table")
    #===========================================================
    # Save Results
    #===========================================================
    Comparison_table.to.csv(
        "model_evaluation_resuts.csv",
        index=False
    )

    return comparison_table





