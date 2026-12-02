import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import pickle
import numpy as np
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import math

dados = pd.read_csv('data/ObesityDataSet.csv', sep=',')
dados = dados.drop('NObeyesdad', axis=1)

dados_numericos = dados[['Age', 'Height', 'Weight', 'CH2O', 'FAF']]
dados_categoricos = dados.drop(columns=dados_numericos.columns)

scaler = MinMaxScaler()
normalizador = scaler.fit(dados_numericos) 

dados_categoricos = pd.get_dummies(dados_categoricos, dtype=int)

dados_numericos_norm = pd.DataFrame(
    normalizador.transform(dados_numericos),
    columns=dados_numericos.columns,
    index=dados_categoricos.index
)

pickle.dump(normalizador, open('modelos/normalizador.pkl', 'wb'))

dados_norm = dados_numericos_norm.join(dados_categoricos)
print("Dados Normalizados:")
print(dados_norm)

pickle.dump(dados_norm.columns, open('modelos/colunas.pkl', 'wb'))

# Hiperparametrização
distorcoes = []
K = range(1, 11)

for i in K: 
    cluster_model = KMeans(n_clusters = i, random_state=42)
    cluster_model.fit(dados_norm)

    distorcoes.append(sum(np.min(
            cdist(dados_norm, cluster_model.cluster_centers_,
                  'euclidean'), axis=1)/dados_norm.shape[0]))
    
dados_norm['cluster'] = cluster_model.labels_
print("Descrição dos clusters:")
print(dados_norm.groupby('cluster').mean())
    
x0 = K[0]
y0 = distorcoes[0]
x1 = K[-1]
y1 = distorcoes[-1]

distancia = []

for i in range(len(distorcoes)):
    x = K[i]
    y = distorcoes[i]
    distancia.append(abs((y1-y0)*x - (x1-x0)*y + x1*y0 - y1*x0) / 
                     math.sqrt((y1-y0)**2 + (x1-x0)**2))
    
numero_clusters_otimo = K[distancia.index(np.max(distancia))]
print("Número ótimo de clusters:", numero_clusters_otimo)

cluster_model = KMeans(
    n_clusters = numero_clusters_otimo,
    random_state=42).fit(dados_norm)

pickle.dump(cluster_model, open('modelos/modelo_clusters.pkl', 'wb'))


