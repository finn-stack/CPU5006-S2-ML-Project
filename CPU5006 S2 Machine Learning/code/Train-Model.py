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

Training Function

Configuration / Constants

Train Logistic Regression

Train Random Forest

Train SVM

Train Neural Network

tore Trained Models

Return Models

Test Training Function
