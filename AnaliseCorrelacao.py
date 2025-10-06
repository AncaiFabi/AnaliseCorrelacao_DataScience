import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd
import numpy as np

# --- 0. PREPARAÇÃO DE DADOS ---
# Carrega o arquivo para um Data Frame
# NOTE: Mude 'HousingData.csv' para 'housing.csv' se este for o nome original
df = pd.read_csv('HousingData.csv') 

# 1. Tratamento de Dados Faltantes (Limpeza)
# Imputa os valores nulos com a mediana de cada coluna
df_limpo = df.fillna(df.median(numeric_only=True)) 
print("Valores nulos após o tratamento:")
print(df_limpo.isnull().sum())


# --- 1. CONCENTRAÇÃO E DISTRIBUIÇÃO ---

# Gera estatísticas descritivas (Relato Numérico Obrigatório)
analise_descritiva = df_limpo.describe().T
print("\nAnálise Descritiva (Estatísticas numéricas):\n", analise_descritiva)

# Gráfico de Quartis (Boxplots)
colunas_numericas = df_limpo.select_dtypes(include=['number']).columns 
plt.figure(figsize=(18, 12)) 
plt.suptitle('1. Distribuição e Quartis das Variáveis Numéricas', fontsize=16)

for i, coluna in enumerate(colunas_numericas):
    plt.subplot(3, 5, i + 1)
    sns.boxplot(y=df_limpo[coluna], color='purple')
    plt.title(coluna, fontsize=10)
    plt.ylabel('')
    
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# --- 2. MODA DAS CATEGÓRICAS ---

coluna_categorica = 'CHAS'
moda_chas = df_limpo[coluna_categorica].mode()[0]
contagem_moda_chas = df_limpo[coluna_categorica].value_counts().max()
print(f"\n2. Moda da coluna {coluna_categorica}: {moda_chas} (ocorrências: {contagem_moda_chas})")


# --- 3. DEMONSTRAÇÃO DE HIPÓTESE (MEDV vs CHAS) ---

# Hipótese Exemplo: "Imóveis que fazem fronteira com o Rio Charles (CHAS=1) têm valor mediano (MEDV) maior."

# Relato Numérico da Hipótese
comparacao = df_limpo.groupby('CHAS')['MEDV'].mean().reset_index()
print("\n3. Relato Numérico da Hipótese (Média de MEDV por CHAS):\n", comparacao)

# Demonstração Gráfica da Hipótese
plt.figure(figsize=(8, 6))
sns.boxplot(x='CHAS', y='MEDV', data=df_limpo, palette=['lightcoral', 'lightgreen'])
plt.title('3. Demonstração de Hipótese: Valor do Imóvel (MEDV) por Proximidade ao Rio Charles (CHAS)')
plt.show()

# --- 4. ANÁLISE DE CORRELAÇÃO ---

# A. Mapa de Calor (Visão Geral de TODAS as correlações)
matriz_correlacao = df_limpo.corr()
plt.figure(figsize=(12, 10))
sns.heatmap(matriz_correlacao, annot=True, fmt=".2f", cmap='coolwarm')
plt.title('4A. Mapa de Calor da Matriz de Correlação (Pearson)')
plt.show()

# B. Correlação e Teste de Hipótese para Pares Chave (Obrigatório)

# Seleciona o par com MAIOR correlação POSITIVA com MEDV: RM
coluna_x_pos = 'RM'
# Seleciona o par com MAIOR correlação NEGATIVA com MEDV: LSTAT
coluna_x_neg = 'LSTAT'

pares_analise = [(coluna_x_pos, 'RM vs MEDV'), (coluna_x_neg, 'LSTAT vs MEDV')]

for coluna, titulo in pares_analise:
    # 1. Gráfico de Dispersão (Scatter Plot)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=df_limpo[coluna], y=df_limpo['MEDV'])
    sns.regplot(x=df_limpo[coluna], y=df_limpo['MEDV'], scatter=False, color='red') # Adiciona a linha de regressão
    plt.title(f'4B. Relação e Correlação: {titulo}')
    plt.show()

    # Altere para referenciar o módulo 'stats'
    correlacao_r, p_value = stats.pearsonr(df_limpo[coluna], df_limpo['MEDV'])
    
    # Interpretação da Força e Direção
    direcao = "Positiva" if correlacao_r > 0 else "Negativa"
    
    # Classificação da Força
    abs_r = abs(correlacao_r)
    if abs_r >= 0.7: forca = "Forte"
    elif abs_r >= 0.5: forca = "Moderada"
    elif abs_r >= 0.3: forca = "Fraca"
    else: forca = "Muito Fraca/Nula"

    # Conclusão do Teste (p-value < 0.05 => Correlação é Significativa)
    confirmacao = "Rejeita-se H0. A correlação é estatisticamente significativa." if p_value < 0.05 else "Não é estatisticamente significativa."

    print(f"\nANÁLISE DO PAR: {coluna} (Valor do Imóvel) vs MEDV:")
    print(f"Valor: {correlacao_r:.4f}")
    print(f"Direção: {direcao}")
    print(f"Força: {forca}")
    print(f"Confirmação (p-value={p_value:.6f}): {confirmacao}")