import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix


df = pd.read_csv("Iris.csv")
print(df.head())

# Check missing values
print(df.isnull().sum())

# Remove Id column if present
if 'Id' in df.columns:
    X = df.drop(['Id', 'Species'], axis=1)
else:
    X = df.drop('Species', axis=1)

y = df['Species']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# Naive Bayes Model
model = GaussianNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Multiclass confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

# Convert to binary (Iris-setosa vs Others) for TP TN FP FN
y_test_bin = (y_test == 'Iris-setosa').astype(int)
y_pred_bin = (y_pred == 'Iris-setosa').astype(int)

cm_bin = confusion_matrix(y_test_bin, y_pred_bin)
print("Binary Confusion Matrix:")
print(cm_bin)

TN, FP, FN, TP = cm_bin.ravel()

accuracy = (TP + TN) / (TP + TN + FP + FN)
error_rate = 1 - accuracy
precision = TP / (TP + FP)
recall = TP / (TP + FN)

print("TP:", TP)
print("TN:", TN)
print("FP:", FP)
print("FN:", FN)

print("Accuracy:", accuracy)
print("Error Rate:", error_rate)
print("Precision:", precision)
print("Recall:", recall)