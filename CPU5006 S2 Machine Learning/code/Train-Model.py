# ==================================================
# Imports
# ==================================================
# LogisticRegression creates a linear classification model.
# It is imported as the project's baseline model so its results
# can be compared with the more complex machine learning models.
from sklearn.linear_model import LogisticRegression
# RandomForestClassifier creates an ensemble model from decision trees.
# It is needed to capture patterns that may not be represented by a linear model.
from sklearn.ensemble import RandomForestClassifier
# SVC provides a Support Vector Machine classifier.
# It is needed to test a different approach for separating image classes.
from sklearn.svm import SVC
# Sequential creates a neural network by stacking layers in order.
# It is needed to build the Keras model used for Fashion-MNIST classification.
from tensorflow.keras.models import Sequential
# Dense adds fully connected neural network layers.
# Flatten converts each image array into a one-dimensional input.
# Input defines the shape of the image data entering the neural network.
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
# preprocessing.py and used to train traditional
# machine learning and neural network models.
#
# Trained models are returned for evaluation and
# performance comparison.
def train_models(
    X_train_flat,
    X_train_cnn,
    y_train
):
    # ==================================================
    # Configuration / Constants
    # ==================================================
    # Configuration values are stored as constants to
    # improve readability and simplify experimentation.
    #
    # Keeping training parameters together allows model
    # settings to be adjusted without modifying the
    # training logic below.    
    RANDOM_STATE = 42
    MAX_ITERATIONS = 1000
    RANDOM_FOREST_TREES = 100
    NEURAL_NETWORK_EPOCHS = 10
    BATCH_SIZE = 32

    # ==================================================
    # Train Logistic Regression
    # ==================================================
    # Logistic Regression is used as the project's
    # baseline classifier.
    #
    # The model was selected because it is simple,
    # computationally efficient and commonly used
    # for classification tasks.
    #
    # This model provides a benchmark against which
    # the performance of more advanced machine
    # learning models can be compared.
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
    # The model was selected because ensemble learning
    # can capture more complex relationships than
    # simple linear models.
    #
    # This allows the performance of a tree-based
    # machine learning approach to be compared against
    # the other classification models.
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
    # The Support Vector Machine (SVM) model is trained
    # using the flattened Fashion-MNIST dataset.
    #
    # SVM attempts to identify optimal decision
    # boundaries between classes and is widely used
    # for image classification problems.
    #
    # This model was selected because it provides a
    # different classification approach from Logistic
    # Regression and Random Forest, allowing the
    # performance of multiple machine learning
    # techniques to be compared.
    svm_model = SVC(kernel="linear") 
    print("Training SVM...")
    svm_start = time.time()

    svm_model.fit(X_train_flat, y_train)

    svm_time = time.time() - svm_start

    # ==================================================
    # Train Neural Network
    # ==================================================
    # An Artificial Neural Network (ANN) is trained
    # using the Fashion-MNIST dataset.
    #
    # The network receives image information, learns
    # relationships between image features and clothing
    # categories, and predicts the most likely class
    # for each image.
    #
    # Neural Networks were selected because they are
    # capable of identifying more complex patterns than
    # many traditional machine learning algorithms and
    # are commonly used for image classification tasks.
    #
    # A Softmax output layer is used to calculate the
    # probability of an image belonging to each of the
    # ten Fashion-MNIST clothing categories.
    neural_network_model = Sequential([
        Input(shape=(28, 28, 1)),

        Conv2D(32, (3, 3), activation="relu"),

        MaxPooling2D((2, 2)),
    
        Conv2D(64, (3, 3), activation="relu"),

        MaxPooling2D((2, 2)),
    
        Flatten(),

        Dense(128, activation="relu"),

        Dense(10, activation="softmax")
    ])

    neural_network_model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    print("Training Neural Network...")

    cnn_start = time.time()

    neural_network_model.fit(
        X_train_cnn,
        y_train,
        epochs=NEURAL_NETWORK_EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    cnn_time = time.time() - cnn_start

    # ==================================================
    # Store Trained Models
    # ==================================================
    # All trained models are stored within a Python
    # dictionary.
    #
    # This allows multiple trained models to be
    # organised under meaningful names and accessed
    # easily during the evaluation stage of the
    # project.
    #
    # The dictionary is returned to the calling
    # program so the models can be used to generate
    # predictions, calculate performance metrics and
    # compare classification results.
    return {
        "models": {
            "logistic_regression": logistic_model,
            "random_forest": random_forest_model,
            "svm": svm_model,
            "neural_network": neural_network_model
        },

        "training_times": {
            "logistic_regression": logistic_time,
            "random_forest": random_forest_time,
            "svm": svm_time,
            "neural_network": cnn_time
        }
    }
# ==================================================
# Test Training Function
# ==================================================
# This section tests the complete training pipeline.
#
# Processed Fashion-MNIST data is imported from
# preprocessing.py and supplied to train_models().
#
# Successful execution demonstrates that all models
# can be trained correctly and returned for later
# evaluation.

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
    print("Models trained:")

    print("\nTraining Times:")

        for model_name, training_time in models["training_times"].items():
         print(f"{model_name}: {training_time:.2f} seconds")

        for model_name in models["models"]:
    print(f"- {model_name}")
