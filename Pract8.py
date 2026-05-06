import seaborn as sns
import matplotlib.pyplot as plt

# Load Titanic dataset
data = sns.load_dataset('titanic')

# Display first 5 rows
print(data.head())

# Display shape of dataset
print("Rows and Columns:", data.shape)

# Display dataset information
print(data.info())

# -----------------------------------
# Pattern 1 : Survival based on gender
sns.countplot(x='sex', hue='survived', data=data)
plt.title("Survival Count by Gender")
plt.show()

# -----------------------------------
# Pattern 2 : Survival based on passenger class
sns.countplot(x='pclass', hue='survived', data=data)
plt.title("Survival Count by Passenger Class")
plt.show()

# -----------------------------------
# Pattern 3 : Age distribution
sns.histplot(data['age'].dropna(), bins=20)
plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# -----------------------------------
# Pattern 4 : Fare distribution (Asked in Question 2)
sns.histplot(data['fare'], bins=30)
plt.title("Fare Distribution of Passengers")
plt.xlabel("Fare")
plt.ylabel("Number of Passengers")
plt.show()