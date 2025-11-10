import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('Salary_Data.csv')

print("\n Dataset Info:")
print(df.info())
print(df.describe())

sns.histplot(df['YearsExperience'], kde=True)
plt.title('Years of Experience Distribution')
plt.show()

sns.histplot(df['Salary'], kde=True)
plt.title('Salary Distribution')
plt.show()

sns.scatterplot(x='YearsExperience', y='Salary', data=df)
plt.title('YearsExperience vs Salary')
plt.show()

print("\n EDA Completed for Salary_Data Dataset.")
