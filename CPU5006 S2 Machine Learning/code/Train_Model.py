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
# The following official documentation and resources were 
# used to understand the implementation and hyperparameters 
# of the machine learning models in this file:
#
# 1. Scikit-Learn Documentation (Logistic Regression): 
#    https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
# 2. Scikit-Learn Documentation (Random Forest): 
#    https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
# 3. Scikit-Learn Documentation (LinearSVC): 
#    https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html
# 4. TensorFlow/Keras Documentation (Sequential model): 
#    https://www.tensorflow.org/api_docs/python/tf/keras/Sequential
# 5. GeeksforGeeks (Random Forest Algorithm): 
#    https://www.geeksforgeeks.org/random-forest-algorithm-in-machine-learning/
# 6. GeeksforGeeks (Support Vector Machine): 
#    https://www.geeksforgeeks.org/support-vector-machine-algorithm/

# ==================================================
# Imports
# ==================================================
# Import the machine learning models, neural
# network components and supporting libraries
# required for model training.
#
# These libraries provide the functionality
# needed to create, train and evaluate the
# classification models used within the project.
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense,
    Flatten,
    Input,
    Conv2D,
    MaxPooling2D
)
import time

# ==================================================
# Training Function
# ==================================================
# This function trains all machine learning models
# used within the project.
#
# Processed Fashion-MNIST data is received from
# preprocessing.py and supplied to each machine
# learning model.
#
# Trained models and training times are returned
# for later evaluation and comparison.
def train_models(
    X_train_flat,
    X_train_cnn,
    y_train
):
    # Model training parameters are stored as constants
    # to improve readability and simplify experimentation.
    #
    # Keeping configuration values together makes it
    # easier to adjust model settings without modifying
    # the training logic throughout the file.
    RANDOM_STATE = 42
    MAX_ITERATIONS = 1000
    RANDOM_FOREST_TREES = 100
    NEURAL_NETWORK_EPOCHS = 10
    BATCH_SIZE = 32
    
    # ==================================================
    # Train Logistic Regression
    # ==================================================
    # Logistic Regression is used as the project's
    # baseline classification model.
    #
    # The model was selected because it is simple,
    # computationally efficient and widely used for
    # classification tasks.
    #
    # Its performance provides a benchmark against
    # which more advanced models can be compared.
    logistic_model = LogisticRegression(   
        max_iter=MAX_ITERATIONS,
        random_state=RANDOM_STATE
    )
    print("Training Logistic Regression...")
    logistic_start = time.time()

    logistic_model.fit(X_train_flat, y_train)

    logistic_time = time.time() - logistic_start
    
    # ==================================================
    # Train Random Forest
    # ==================================================
    # Random Forest combines multiple decision trees
    # to improve prediction accuracy and reduce
    # overfitting.
    #
    # The model was selected because ensemble
    # learning can capture more complex patterns
    # than simple linear classifiers.
    random_forest_model = RandomForestClassifier(
        n_estimators=RANDOM_FOREST_TREES,
        random_state=RANDOM_STATE
    )
    print("Training Random Forest...")
    rf_start = time.time()

    random_forest_model.fit(X_train_flat, y_train)

    random_forest_time = time.time() - rf_start

    # ==================================================
    # Train Support Vector Machine
    # ==================================================
    # The Support Vector Machine model is trained
    # using the flattened Fashion-MNIST dataset.
    #
    # SVM attempts to identify optimal decision
    # boundaries between classes and provides an
    # alternative machine learning approach for
    # performance comparison.
    svm_model = LinearSVC(
        random_state=RANDOM_STATE,
        max_iter=1000
    )

    print("Training SVM...")
    svm_start = time.time()

    svm_model.fit(
        X_train_flat,
        y_train
    )

    svm_time = time.time() - svm_start

    # ==================================================
    # Train Convolutional Neural Network (CNN)
    # ==================================================
    # A Convolutional Neural Network is trained
    # using the Fashion-MNIST image dataset.
    #
    # CNNs preserve spatial relationships between
    # pixels and automatically extract image
    # features such as edges, shapes and textures.
    #
    # This makes them particularly suitable for
    # image classification problems.
    cnn_model = Sequential([
        Input(shape=(28, 28, 1)),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dense(10, activation="softmax")
    ])

    cnn_model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    print("Training CNN...")

    cnn_start = time.time()

    # A validation split of 10% is used to monitor
    # performance on unseen training data during
    # model learning.
    #
    # This helps identify whether the model is
    # learning effectively and provides data for
    # generating training curve visualisations.
    history = cnn_model.fit(
        X_train_cnn,
        y_train,
        epochs=NEURAL_NETWORK_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=0
    )

    cnn_time = time.time() - cnn_start

    # Training has completed for all models and
    # the results are now ready for evaluation.
    print("All models trained successfully.")

    # ==================================================
    # Return Models and Data
    # ==================================================
    # All trained models, training times and CNN
    # training history are stored within a
    # dictionary.
    #
    # Returning these values allows later modules
    # to perform evaluation, generate visualisations
    # and compare overall model performance.
    return {
        "cnn_history": history,
        "models": {
            "logistic_regression": logistic_model,
            "random_forest": random_forest_model,
            "svm": svm_model,
            "cnn": cnn_model
        },
        "training_times": {
            "logistic_regression": logistic_time,
            "random_forest": random_forest_time,
            "svm": svm_time,
            "cnn": cnn_time        
        }
    }

# ==================================================
# Test Training Function
# ==================================================
# This section tests the complete training
# workflow.
#
# Processed Fashion-MNIST data is imported from
# preprocessing.py and supplied to the training
# function.
#
# Successful execution demonstrates that all
# models can be trained correctly and returned
# for later evaluation.
if __name__ == "__main__":
    from preprocessing import preprocess_data

    (
        X_train_flat,
        X_test_flat,
        X_train_cnn,
        X_test_cnn,
        y_train,
        y_test,
        class_names
    ) = preprocess_data()

    models = train_models(
        X_train_flat,
        X_train_cnn,
        y_train
    )

    print("Training completed successfully.")

