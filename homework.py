import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

sns.set(style="ticks")

iris=pd.read_csv("Iris Dataset.csv")

print(iris.head())

print(iris.tail())

print(iris.info())


sns.histplot(iris["SepalLengthCm"], kde=True)
plt.show()

sns.scatterplot(x="SepalLengthCm", y="PetalLengthCm", hue="Species", data=iris)
plt.show()

sns.jointplot(x="SepalLengthCm", y="PetalLengthCm", data=iris)
plt.show()

sns.jointplot(x="SepalLengthCm", y="PetalLengthCm", data=iris, kind="hex")
plt.show()

sns.pairplot(iris.drop("Id", axis=1), hue="Species")
plt.show()

sns.boxplot(x="Species", y="SepalLengthCm", data=iris)
plt.show()

sns.swarmplot(x="Species", y="PetalLengthCm", data=iris)
plt.show()

sns.barplot(x="Species", y="SepalLengthCm", data=iris)
plt.show()

sns.pointplot(x="Species", y="PetalLengthCm", data=iris)
plt.show()