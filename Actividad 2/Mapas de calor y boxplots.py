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
print("¿Hay alguna variable que no aporta información?")
print("r: El Customer ID no aporta mucho.")
print("Si tuvieras que eliminar variables, ¿cuáles quitarías y por qué?")
print("r: Terminaria eliminando el Customer ID o el spending score ya que en la información general son bastante irrelevantes.")
print("¿Existen variables que tengan datos extraños?")
print("r: No, todas las varibles parecen tener datos coherentes.")
print("Si comparas las variables, ¿todas están en rangos similares? ¿Crees que esto afecte?")
print("r: No, algunas variables como el Age y Annual Income tienen rngos muy diferentes, esto puede afectar algunos modelos de machine learning que son sensibles a la escala de las variables.")
print("¿Puedes encontrar grupos qué se parezcan? ¿Qué grupos son estos?")
print("r: Si, por ejemplo, los clientes con ingresos anuales altos y puntajes de gasto alto, forman un grupo.")
