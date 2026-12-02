import pandas as pd
import pickle

# 1. Carregar objetos
colunas_treino = pickle.load(open('modelos/colunas.pkl', 'rb')) 
normalizador = pickle.load(open('modelos/normalizador.pkl', 'rb'))
modelo_clusters = pickle.load(open('modelos/modelo_clusters.pkl', 'rb'))

# 2. Dados do paciente
novos_dados_num = [[25, 1.65, 70, 2, 3]]
colunas_num_nomes = ['Age', 'Height', 'Weight', 'CH2O', 'FAF']

novos_dados_cat = {
    "Gender": ["Female"],
    "family_history_with_overweight": ["yes"],
    "FAVC": ["yes"],
    "CAEC": ["Sometimes"],
    "SMOKE": ["no"],
    "SCC": ["no"],
    "CALC": ["Sometimes"],
    "MTRANS": ["Public_Transportation"]
}

# 3. Processar Numéricos (Convertendo para DataFrame antes do transform para evitar avisos)
df_para_norm = pd.DataFrame(novos_dados_num, columns=colunas_num_nomes)
dados_num_norm = normalizador.transform(df_para_norm)
df_num = pd.DataFrame(dados_num_norm, columns=colunas_num_nomes)

# 4. Processar Categóricos
df_cat = pd.get_dummies(pd.DataFrame(novos_dados_cat), dtype=int)

# 5. Juntar e Alinhar
paciente_atual = pd.concat([df_num, df_cat], axis=1)

# Criar DataFrame com zeros
df_final = pd.DataFrame(0, index=[0], columns=colunas_treino)

print("Dados do paciente atual: ")
print(paciente_atual)

# Preencher as colunas que coincidem
for col in paciente_atual.columns:
    if col in df_final.columns:
        df_final[col] = paciente_atual[col].values

df_final['cluster'] = 0 

cols_com_cluster = list(colunas_treino)
if 'cluster' not in cols_com_cluster:
    cols_com_cluster.append('cluster')

# Agora reordenamos com a lista atualizada
df_final = df_final.reindex(columns=cols_com_cluster, fill_value=0)

# 6. Prever cluster
try:
    cluster = modelo_clusters.predict(df_final)
    print(f"Sucesso! Cluster previsto: {cluster[0]}")
except Exception as e:
    print(f"Erro fatal: {e}")