import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# Load Boston Housing Dataset
df = pd.read_csv("Boston-Housing-Dataset.csv")

# Remove extra spaces from column names if any
df.columns = df.columns.str.strip()

# Display first 5 rows
print("First 5 Records:")
print(df.head())

# Dataset information
print("\nDataset Info:")
print(df.info())

# Statistical summary
print("\nDataset Description:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Separate independent variables (features) and dependent variable (target)
X = df.drop('MEDV', axis=1)
y = df['MEDV']

# Split dataset into training set and testing set
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Linear Regression Model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict house prices on testing data
y_pred = model.predict(X_test)

# Model Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# Print regression equation parameters
print("\nIntercept:", model.intercept_)
print("Coefficients:", model.coef_)

# Scatter plot of Actual vs Predicted Prices
plt.scatter(y_test, y_pred)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()