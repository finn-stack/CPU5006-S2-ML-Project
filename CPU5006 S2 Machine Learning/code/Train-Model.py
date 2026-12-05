# ==================================================
# Imports
# ==================================================
# Logistic Regression is used as a baseline model
# for performance comparison.
from sklearn.linear_model import LogisticRegression
# Random Forest is used as an ensemble learning
# model that combines multiple decision trees.
from sklearn.ensemble import RandomForestClassifier
# Support Vector Machine is included as a widely
# used classification algorithm for image datasets.
from sklearn.svm import SVC
# TensorFlow/Keras components are used to create
# and train a neural network model.
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Input
# Imports the processed Fashion-MNIST dataset
# from preprocessing.py.
from preprocessing import preprocess_data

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

Configuration / Constants

Train Logistic Regression

Train Random Forest

Train SVM

Train Neural Network

tore Trained Models

Return Models

Test Training Function



















