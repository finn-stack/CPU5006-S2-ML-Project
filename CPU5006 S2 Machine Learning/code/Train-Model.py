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
from tensorflow.keras.layers import Dense, Flatten, Input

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
    """Train and return the project's four classification models."""
    # Configuration values are kept together for easy experimentation.
    RANDOM_STATE = 42
    MAX_ITERATIONS = 1000
    RANDOM_FOREST_TREES = 100
    NEURAL_NETWORK_EPOCHS = 10
    BATCH_SIZE = 32

    # Logistic Regression provides a simple baseline.
    logistic_model = LogisticRegression(
        max_iter=MAX_ITERATIONS,
        random_state=RANDOM_STATE
    )
    print("Training Logistic Regression...")
    logistic_model.fit(X_train_flat, y_train)

    # Random Forest combines multiple decision trees.
    random_forest_model = RandomForestClassifier(
        n_estimators=RANDOM_FOREST_TREES,
        random_state=RANDOM_STATE
    )
    print("Training Random Forest...")
    random_forest_model.fit(X_train_flat, y_train)

    # SVM is trained on the same flattened image data.
    svm_model = SVC()
    print("Training SVM...")
    svm_model.fit(X_train_flat, y_train)

    # Flatten image inputs before passing them to dense layers.
    neural_network_model = Sequential([
        Input(shape=X_train_cnn.shape[1:]),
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
    neural_network_model.fit(
        X_train_cnn,
        y_train,
        epochs=NEURAL_NETWORK_EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    # Return all fitted models for evaluation and comparison.
    return {
        "logistic_regression": logistic_model,
        "random_forest": random_forest_model,
        "svm": svm_model,
        "neural_network": neural_network_model
    }

Configuration / Constants

Train Logistic Regression

Train Random Forest

Train SVM

Train Neural Network

tore Trained Models

Return Models

Test Training Function
