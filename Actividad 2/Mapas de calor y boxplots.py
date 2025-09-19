# Importar librerías
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.chdir(r"C:\Users\Usuario\Documentos\retoAnalitica")

df = pd.read_csv("Mall_Customers.csv")

print("Primeras filas del dataset:")
print(df.head())

print("\nInformación del DataFrame:")
print(df.info())

plt.figure(figsize=(10,6))
sns.boxplot(data=df.select_dtypes(include="number")) 
plt.title("Boxplots de las variables numéricas")
plt.show()

df.hist(figsize=(10,8), bins=20, color="skyblue")
plt.suptitle("Histogramas de las variables")
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Mapa de calor de correlaciones")
plt.show()

print("\nResumen estadístico de las variables numéricas:")
print(df.describe()) 