# Obesity Cluster — Segmentação de Perfis de Obesidade

Projeto de Machine Learning desenvolvido em **Python** para agrupamento (*clustering*) de dados relacionados a hábitos alimentares, condição física e níveis de obesidade, incluindo pipeline de treinamento e script de inferência para novos dados.

---

## Sobre o Projeto

O **obesity_cluster** aplica técnicas de aprendizagem não supervisionada sobre a base de dados `ObesityDataSet.csv` para identificar padrões e segmentar indivíduos em grupos (clusters) com características semelhantes. 

Além do treinamento e normalização dos dados, o projeto serializa o modelo e os pré-processadores em arquivos `.pkl`, permitindo realizar predições rápidas e consistentes em novos registros sem necessidade de re-treinamento.

---

## Estrutura do Repositório

```text
obesity_cluster/
├── data/
│   └── ObesityDataSet.csv       # Base de dados utilizada para treinamento e análise
├── modelos/
│   ├── modelo_clusters.pkl      # Modelo de clusterização treinado e serializado
│   ├── normalizador.pkl         # Objeto scaler serializado para padronização das variáveis
│   └── colunas.pkl              # Lista/estrutura das colunas esperadas pelo modelo
├── src/
│   ├── cluster_obesity.py       # Script principal de pré-processamento, normalização e treinamento
│   └── inferencia_obesity.py    # Script para carregar os artefatos salvos e classificar novos dados
└── README.md                    # Documentação do projeto
```


---

## Tecnologias Utilizadas

- **Linguagem:** Python 3
- **Manipulação de Dados:** Pandas, NumPy
- **Machine Learning e Pré-processamento:** Scikit-learn
- **Serialização de Modelos:** Pickle / Joblib

---

## Como Executar o Projeto

### Pré-requisitos
Certifique-se de ter o **Python 3** instalado, juntamente com as bibliotecas de ciência de dados:

```bash
pip install pandas numpy scikit-learn
```

### 1. Clonar o repositório
```bash
git clone https://github.com
cd obesity_cluster
```

### 2. Treinar o modelo e gerar os artefatos (`.pkl`)
Caso queira executar o pipeline completo de treinamento a partir do dataset:
```bash
python cluster_obesity.py
```
*Este script processa o `ObesityDataSet.csv` e gera/atualiza os arquivos `modelo_clusters.pkl`, `normalizador.pkl` e `colunas.pkl`.*

### 3. Realizar inferência com novos dados
Para testar a classificação de novos perfis utilizando os modelos já treinados:
```bash
python inferencia_obesity.py
```

---
