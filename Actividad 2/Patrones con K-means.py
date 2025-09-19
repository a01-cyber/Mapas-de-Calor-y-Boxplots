import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import numpy as np

import matplotlib.pyplot as plt

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
print("Primeras filas del dataset:\n", df.head())

sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Mapa de calor de correlación")
plt.show()

inertia = []
k_range = range(1, 10)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(df)
    inertia.append(kmeans.inertia_)

plt.plot(k_range, inertia, marker='o')
plt.xlabel('Número de clusters k')
plt.ylabel('Inercia')
plt.title('Método del codo para determinar k')
plt.show()

k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(df)
centers = kmeans.cluster_centers_
print("Centros de los clusters:\n", centers)

distancias = cdist(centers, centers, metric='euclidean')
print("Distancias entre centros:\n", distancias)

print("¿Crees que estos centros puedan ser representativos de los datos?¿Por qué?")
print("r:Sí, los centros pueden ser representativos porque muestran el promedio de reacciones y comentarios para cada grupo de publicaciones.")
print("¿Cómo obtuviste el valor de k a usar?")
print("r: Se puede usar el método del codo con la columna num_reactions o combinando todas las métricas de interacción para calcular la inercia de los clusters. Observando el gráfico de inercia, el punto donde la disminución se vuelve más lenta indica el número óptimo de clusters.")
print("¿Los centros serían más representativos si usaras un valor más alto? ¿Más bajo?")
print("r:Con un k más alto, los clusters serían más pequeños y específicos; capturarían diferencias muy finas entre publicaciones, pero podrían perder representatividad general. Con un k más bajo, los clusters englobarían muchas publicaciones diferentes, mezclando interacciones altas y bajas, y los centros serían menos precisos para cada tipo de publicación.")
print("¿Qué distancia tienen los centros entre sí? ¿Hay alguno que este muy cercano a otros?")
print("r:Calculando la distancia entre centros, usando num_likes, num_loves, num_comments, podemos ver qué tan diferentes son los grupos.Si algún centro está muy cercano a otro, significa que esos clusters representan publicaciones con patrones de interacción muy similares.")
print("¿Qué pasaría con los centros si tuviéramos muchos outliers en el análisis de cajas y bigotes?")
print("r: Los centros se desplazarían hacia los outliers, publicaciones extremadamente populares o con pocas interacciones podrían distorsionar el valor promedio, haciendo que el centro no represente el “tipo de publicación típico” del cluster.")
print("¿Qué puedes decir de los datos basándose en los centros?")
print("r: Un cluster puede representar publicaciones muy populares con muchas reacciones, comentarios y compartidos. Otro cluster puede representar publicaciones menos interactivas o de nicho.")")
