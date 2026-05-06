import seaborn as sns
import matplotlib.pyplot as plt

# Load Titanic dataset
data = sns.load_dataset('titanic')

# Display first few rows
print(data.head())

# Display shape
print("Dataset Shape:", data.shape)

# Boxplot of age distribution with gender and survival
sns.boxplot(x='sex', y='age', hue='survived', data=data)

plt.title("Age Distribution by Gender and Survival")
plt.xlabel("Gender")
plt.ylabel("Age")
plt.show()