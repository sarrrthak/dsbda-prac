import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load Iris dataset
iris = load_iris()

# Convert into DataFrame
data = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add species column
data['species'] = iris.target

# Display first 5 rows
print(data.head())

# Display dataset info
print(data.info())

# -----------------------------
# 1. List features and types
print("\nFeatures and Data Types:")
print(data.dtypes)

# -----------------------------
# 2. Histogram for each feature
data.hist(figsize=(10,8))
plt.suptitle("Histogram of Iris Features")
plt.show()

# -----------------------------
# 3. Boxplot for each feature
for col in data.columns[:-1]:
    sns.boxplot(y=data[col])
    plt.title("Boxplot of " + col)
    plt.show()

# -----------------------------
# 4. Basic statistical summary
print("\nStatistical Summary:")
print(data.describe())