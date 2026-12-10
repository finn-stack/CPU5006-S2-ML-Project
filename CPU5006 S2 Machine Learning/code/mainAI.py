# ==================================================
# Imports
# ==================================================
import numpy as np #numerical operations  
import matplotlib.pyplot as plt #displays clothing images 
from tensorflow.keras.datasets import fashion_mnist #loads fashion-MNIST dataset

from preprocessing import preprocess_data #data preparation function
from train_model import train_models #model training function
from evaluate_model import evaluate_models #evaluation function

# ==================================================
# Main Function
# ==================================================
def main():
    results = {
        "logistic_regression": {
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1_score": None
    },
    "cnn": {
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1_score": None
    },
    "svm": {
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1_score": None
    },
    "random_forest": {
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1_score": None
    }
}
    # ==============================================
    # Display Program Information
    # ==============================================
    print("=" * 50)
    print("Fashion-MNIST Classification Project")
    print("=" * 50)
    
    # ==================================================
    # Load and Preprocess Dataset
    # ==================================================

    (
        X_train_flat,
        X_test_flat,
        X_train_cnn,
        X_test_cnn,
        y_train,
        y_test,
        class_names
    ) = preprocess_data()


    # ==================================================
    # Train Models
    # ==================================================

    models = train_models(
        X_train_flat,
        X_train_cnn,
        y_train
    )


    # ==================================================
    # Display Model Information
    # ==================================================

    display_model_information(models)


    # ==================================================
    # Save Trained Models
    # ==================================================

    save_trained_models(models)


    # ==================================================
    # Evaluate Models
    # ==================================================

    results = evaluate_models(
        models,
        X_test_flat,
        X_test_cnn,
        y_test
    )


    # ==================================================
    # Display Final Results
    # ==================================================

    print("\nFinal Results")

    print(results)


    return results


# ==================================================
# Run Application
# ==================================================

if __name__ == "__main__":

    main()




# Data flow between project files.
# Defines the information passed between modules
# and the expected outputs returned to mainAI.py.


#preprocessing (Now mainAI.py has the processed dataset.)
#X_train, X_test, y_train, y_test = preprocess_data()


#trinaing models 
#models = train_models(
    #X_train,
    #y_train
#)




#evaluation 
#results = evaluate_models(
    #models,
    #X_test,
    #y_test
#)



#save_results(results)












