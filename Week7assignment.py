# Importing necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Loading the Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Data exploration
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Information:")
df.info()
print("\nSummary Statistics:")
print(df.describe())
print("\nSpecies Count:")
print(df['species'].value_counts())

# Basic data analysis
print("\nMean measurements by species:")
print(df.groupby('species').mean())
print("\nCorrelation Matrix:")
print(df.select_dtypes(include='number').corr())

# Visualization
plt.figure(figsize=(15, 10))

# Scatter plot
plt.subplot(2, 3, 1)
sns.scatterplot(data=df, x='sepal length (cm)', y='sepal width (cm)', hue='species')
plt.title('Sepal Length vs Width')

plt.subplot(2, 3, 2)
sns.scatterplot(data=df, x='petal length (cm)', y='petal width (cm)', hue='species')
plt.title('Petal Length vs Width')

# Box plots
plt.subplot(2, 3, 3)
sns.boxplot(data=df, x='species', y='sepal length (cm)')
plt.title('Sepal Length by Species')

plt.subplot(2, 3, 4)
sns.boxplot(data=df, x='species', y='petal length (cm)')
plt.title('Petal Length by Species')

# Correlation heatmap
plt.subplot(2, 3, 5)
numeric_df = df.select_dtypes(include='number')
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')

# Pairplot
plt.subplot(2, 3, 6)
sns.pairplot(df, hue='species')
plt.suptitle('Pair Plot of Iris Features', y=1.02)

plt.tight_layout()
plt.show()