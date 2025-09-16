#!/usr/bin/env python3
"""
CHECKPOINT 01 – Data Science e Machine Learning no Python
Individual Household Electric Power Consumption & Appliances Energy Prediction

Este script implementa todos os 35 exercícios solicitados no checkpoint.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf
import warnings
warnings.filterwarnings('ignore')

# Configuração para melhor visualização
plt.style.use('default')
sns.set_palette("husl")

print("="*80)
print("CHECKPOINT 01 – Data Science e Machine Learning")
print("="*80)

# ============================================================================
# PARTE 1 – Exercícios iniciais com Individual Household Electric Power Consumption
# ============================================================================

print("\n" + "="*60)
print("PARTE 1 – Individual Household Electric Power Consumption")
print("="*60)

# 1. Carregue o dataset e exiba as 10 primeiras linhas
print("\n1. Carregando o dataset e exibindo as 10 primeiras linhas:")
df = pd.read_csv('household_power_consumption.txt', sep=';', low_memory=False)
print(df.head(10))
print(f"Shape do dataset: {df.shape}")

# 2. Explique a diferença entre as variáveis Global_active_power e Global_reactive_power
print("\n2. Diferença entre Global_active_power e Global_reactive_power:")
print("Global_active_power: Potência ativa global consumida pela residência (kilowatts)")
print("Global_reactive_power: Potência reativa global consumida pela residência (kilowatts)")
print("A potência ativa é a energia efetivamente consumida, enquanto a reativa")
print("é a energia que oscila entre fonte e carga sem ser consumida.")

# 3. Verifique se existem valores ausentes no dataset. Quantifique-os.
print("\n3. Verificando valores ausentes:")
# Substituir '?' por NaN
df = df.replace('?', np.nan)
missing_values = df.isnull().sum()
print("Valores ausentes por coluna:")
print(missing_values)
print(f"Total de valores ausentes: {missing_values.sum()}")

# 4. Converta a coluna Date para o tipo datetime e crie uma nova coluna com o dia da semana
print("\n4. Convertendo Date para datetime e criando coluna dia da semana:")
df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y')
df['Day_of_Week'] = df['Date'].dt.day_name()
print("Primeiras 5 linhas com nova coluna:")
print(df[['Date', 'Day_of_Week']].head())

# Converter colunas numéricas
numeric_columns = ['Global_active_power', 'Global_reactive_power', 'Voltage', 
                  'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 5. Filtre os registros apenas do ano de 2007 e calcule a média de consumo diário
print("\n5. Filtrando dados de 2007 e calculando média diária:")
df_2007 = df[df['Date'].dt.year == 2007].copy()
daily_consumption_2007 = df_2007.groupby(df_2007['Date'].dt.date)['Global_active_power'].mean()
print(f"Média de consumo diário em 2007: {daily_consumption_2007.mean():.4f} kW")
print(f"Número de dias com dados em 2007: {len(daily_consumption_2007)}")

# 6. Gere um gráfico de linha mostrando a variação de Global_active_power em um único dia
print("\n6. Gráfico de variação de Global_active_power em um dia:")
# Escolhendo o primeiro dia com dados completos
sample_date = '2007-01-01'
df_day = df[df['Date'].dt.date == pd.to_datetime(sample_date).date()].copy()
if not df_day.empty:
    plt.figure(figsize=(12, 6))
    plt.plot(range(len(df_day)), df_day['Global_active_power'])
    plt.title(f'Variação de Global_active_power em {sample_date}')
    plt.xlabel('Medições ao longo do dia')
    plt.ylabel('Global_active_power (kW)')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('global_active_power_daily.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Gráfico salvo como 'global_active_power_daily.png'")

# 7. Crie um histograma da variável Voltage
print("\n7. Histograma da variável Voltage:")
plt.figure(figsize=(10, 6))
plt.hist(df['Voltage'].dropna(), bins=50, alpha=0.7, edgecolor='black')
plt.title('Distribuição da Voltagem')
plt.xlabel('Voltage (V)')
plt.ylabel('Frequência')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('voltage_histogram.png', dpi=300, bbox_inches='tight')
plt.close()
print("Gráfico salvo como 'voltage_histogram.png'")
print("Observação: A distribuição da voltagem parece ser aproximadamente normal,")
print("centrada em torno de 240V, que é o padrão europeu.")

# 8. Calcule o consumo médio por mês em todo o período disponível
print("\n8. Consumo médio por mês:")
df['Year_Month'] = df['Date'].dt.to_period('M')
monthly_consumption = df.groupby('Year_Month')['Global_active_power'].mean()
print("Consumo médio mensal (primeiros 12 meses):")
print(monthly_consumption.head(12))

# 9. Identifique o dia com maior consumo de energia ativa global
print("\n9. Dia com maior consumo de energia ativa global:")
daily_consumption = df.groupby(df['Date'].dt.date)['Global_active_power'].mean()
max_consumption_day = daily_consumption.idxmax()
max_consumption_value = daily_consumption.max()
print(f"Dia com maior consumo: {max_consumption_day}")
print(f"Consumo médio neste dia: {max_consumption_value:.4f} kW")

# 10. Compare o consumo médio de energia ativa global em dias de semana vs finais de semana
print("\n10. Comparação consumo dias de semana vs finais de semana:")
df['Is_Weekend'] = df['Day_of_Week'].isin(['Saturday', 'Sunday'])
weekday_consumption = df[~df['Is_Weekend']]['Global_active_power'].mean()
weekend_consumption = df[df['Is_Weekend']]['Global_active_power'].mean()
print(f"Consumo médio em dias de semana: {weekday_consumption:.4f} kW")
print(f"Consumo médio em finais de semana: {weekend_consumption:.4f} kW")
print(f"Diferença: {abs(weekday_consumption - weekend_consumption):.4f} kW")

# 11. Calcule a correlação entre as variáveis principais
print("\n11. Correlação entre variáveis principais:")
correlation_vars = ['Global_active_power', 'Global_reactive_power', 'Voltage', 'Global_intensity']
correlation_matrix = df[correlation_vars].corr()
print(correlation_matrix)

# Visualizar matriz de correlação
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Matriz de Correlação - Variáveis Principais')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("Matriz de correlação salva como 'correlation_matrix.png'")

# 12. Crie uma nova variável Total_Sub_metering
print("\n12. Criando variável Total_Sub_metering:")
df['Total_Sub_metering'] = df['Sub_metering_1'] + df['Sub_metering_2'] + df['Sub_metering_3']
print("Estatísticas da nova variável:")
print(df['Total_Sub_metering'].describe())

# 13. Verifique se há mês em que Total_Sub_metering ultrapassa a média de Global_active_power
print("\n13. Comparando Total_Sub_metering com média de Global_active_power por mês:")
monthly_stats = df.groupby('Year_Month').agg({
    'Total_Sub_metering': 'mean',
    'Global_active_power': 'mean'
}).dropna()

monthly_stats['Sub_exceeds_Global'] = monthly_stats['Total_Sub_metering'] > monthly_stats['Global_active_power']
exceeding_months = monthly_stats[monthly_stats['Sub_exceeds_Global']]
print(f"Número de meses onde Total_Sub_metering > Global_active_power: {len(exceeding_months)}")
if len(exceeding_months) > 0:
    print("Primeiros 5 meses onde isso ocorre:")
    print(exceeding_months.head())

# 14. Faça um gráfico de série temporal do Voltage para 2008
print("\n14. Gráfico de série temporal do Voltage para 2008:")
df_2008 = df[df['Date'].dt.year == 2008].copy()
if not df_2008.empty:
    # Amostragem para reduzir o número de pontos
    df_2008_sample = df_2008.iloc[::100]  # Pega 1 a cada 100 pontos
    
    plt.figure(figsize=(15, 6))
    plt.plot(df_2008_sample['Date'], df_2008_sample['Voltage'], alpha=0.7)
    plt.title('Série Temporal da Voltagem - 2008')
    plt.xlabel('Data')
    plt.ylabel('Voltage (V)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('voltage_timeseries_2008.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Gráfico salvo como 'voltage_timeseries_2008.png'")

# 15. Compare consumo entre meses de verão e inverno (hemisfério norte)
print("\n15. Comparação consumo verão vs inverno (hemisfério norte):")
df['Month'] = df['Date'].dt.month
summer_months = [6, 7, 8]  # Junho, Julho, Agosto
winter_months = [12, 1, 2]  # Dezembro, Janeiro, Fevereiro

summer_consumption = df[df['Month'].isin(summer_months)]['Global_active_power'].mean()
winter_consumption = df[df['Month'].isin(winter_months)]['Global_active_power'].mean()

print(f"Consumo médio no verão: {summer_consumption:.4f} kW")
print(f"Consumo médio no inverno: {winter_consumption:.4f} kW")
print(f"Diferença (inverno - verão): {winter_consumption - summer_consumption:.4f} kW")

# 16. Amostragem aleatória de 1% e comparação de distribuição
print("\n16. Amostragem aleatória de 1% e comparação de distribuição:")
df_sample = df.sample(frac=0.01, random_state=42)
print(f"Tamanho da amostra: {len(df_sample)}")
print("Estatísticas Global_active_power - Dataset completo:")
print(df['Global_active_power'].describe())
print("Estatísticas Global_active_power - Amostra 1%:")
print(df_sample['Global_active_power'].describe())

# 17. Normalização Min-Max Scaling
print("\n17. Normalização Min-Max Scaling:")
scaler = MinMaxScaler()
numeric_cols_for_scaling = ['Global_active_power', 'Global_reactive_power', 'Voltage', 'Global_intensity']
df_for_scaling = df[numeric_cols_for_scaling].dropna()
df_normalized = pd.DataFrame(
    scaler.fit_transform(df_for_scaling),
    columns=[f'{col}_normalized' for col in numeric_cols_for_scaling]
)
print("Primeiras 5 linhas dos dados normalizados:")
print(df_normalized.head())

# 18. K-means para segmentar dias em 3 grupos
print("\n18. K-means para segmentação de dias:")
# Preparar dados diários
daily_data = df.groupby(df['Date'].dt.date).agg({
    'Global_active_power': 'mean',
    'Global_reactive_power': 'mean',
    'Voltage': 'mean',
    'Global_intensity': 'mean'
}).dropna()

# Normalizar dados para K-means
scaler_kmeans = MinMaxScaler()
daily_data_scaled = scaler_kmeans.fit_transform(daily_data)

# Aplicar K-means
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(daily_data_scaled)
daily_data['Cluster'] = clusters

print("Distribuição dos clusters:")
print(pd.Series(clusters).value_counts().sort_index())
print("\nCentroides dos clusters (dados originais):")
for i in range(3):
    cluster_data = daily_data[daily_data['Cluster'] == i]
    print(f"Cluster {i}:")
    print(cluster_data.mean())
    print()

# 19. Decomposição de série temporal (6 meses)
print("\n19. Decomposição de série temporal (6 meses):")
# Usar dados de 2007 (6 primeiros meses)
df_6months = df[(df['Date'] >= '2007-01-01') & (df['Date'] < '2007-07-01')].copy()
if len(df_6months) > 0:
    # Reamostrar para dados diários
    daily_series = df_6months.groupby(df_6months['Date'].dt.date)['Global_active_power'].mean()
    daily_series.index = pd.to_datetime(daily_series.index)
    
    # Remover valores nulos e interpolar se necessário
    daily_series = daily_series.dropna()
    if len(daily_series) > 14:  # Precisa de pelo menos 2 períodos completos
        # Decomposição
        decomposition = seasonal_decompose(daily_series, model='additive', period=7)  # período semanal
        
        # Plotar decomposição
        fig, axes = plt.subplots(4, 1, figsize=(15, 12))
        decomposition.observed.plot(ax=axes[0], title='Série Original')
        decomposition.trend.plot(ax=axes[1], title='Tendência')
        decomposition.seasonal.plot(ax=axes[2], title='Sazonalidade')
        decomposition.resid.plot(ax=axes[3], title='Resíduo')
        plt.tight_layout()
        plt.savefig('time_series_decomposition.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Decomposição salva como 'time_series_decomposition.png'")
    else:
        print("Dados insuficientes para decomposição sazonal")

# 20. Regressão linear simples
print("\n20. Regressão linear simples Global_active_power vs Global_intensity:")
# Preparar dados sem valores nulos
regression_data = df[['Global_active_power', 'Global_intensity']].dropna()
X = regression_data[['Global_intensity']]
y = regression_data['Global_active_power']

# Dividir dados
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Treinar modelo
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Predições
y_pred = lr_model.predict(X_test)

# Avaliar modelo
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.4f}")
print(f"R²: {r2:.4f}")
print(f"Coeficiente: {lr_model.coef_[0]:.4f}")
print(f"Intercepto: {lr_model.intercept_:.4f}")

print("\n" + "="*60)
print("PARTE 2 – Exercícios adicionais no dataset inicial")
print("="*60)

# 21. Séries temporais por hora
print("\n21. Séries temporais por hora:")
# Combinar Date e Time
df['DateTime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str))
df_hourly = df.set_index('DateTime').resample('H')['Global_active_power'].mean()

# Identificar horários de maior consumo
hourly_pattern = df_hourly.groupby(df_hourly.index.hour).mean()
peak_hour = hourly_pattern.idxmax()
print(f"Horário de maior consumo médio: {peak_hour}:00")
print("Consumo médio por hora do dia (primeiras 12 horas):")
print(hourly_pattern.head(12))

# 22. Autocorrelação do consumo
print("\n22. Autocorrelação do consumo:")
# Calcular autocorrelação para diferentes lags
lags = [1, 24, 48]  # 1h, 24h, 48h
autocorr_results = {}

for lag in lags:
    autocorr = acf(df_hourly.dropna(), nlags=lag, fft=True)[lag]
    autocorr_results[f'{lag}h'] = autocorr
    print(f"Autocorrelação em {lag}h: {autocorr:.4f}")

print("Interpretação: Valores próximos a 1 indicam forte padrão repetitivo.")

# 23. Redução de dimensionalidade com PCA
print("\n23. Redução de dimensionalidade com PCA:")
pca_vars = ['Global_active_power', 'Global_reactive_power', 'Voltage', 'Global_intensity']
pca_data = df[pca_vars].dropna()

# Normalizar dados
scaler_pca = MinMaxScaler()
pca_data_scaled = scaler_pca.fit_transform(pca_data)

# Aplicar PCA
pca = PCA(n_components=2)
pca_result = pca.fit_transform(pca_data_scaled)

print("Variância explicada por cada componente:")
print(f"PC1: {pca.explained_variance_ratio_[0]:.4f}")
print(f"PC2: {pca.explained_variance_ratio_[1]:.4f}")
print(f"Total: {sum(pca.explained_variance_ratio_):.4f}")

# 24. Visualização de clusters no espaço PCA
print("\n24. Visualização de clusters no espaço PCA:")
# Aplicar K-means nos dados PCA
kmeans_pca = KMeans(n_clusters=3, random_state=42)
clusters_pca = kmeans_pca.fit_predict(pca_result)

# Plotar
plt.figure(figsize=(10, 8))
scatter = plt.scatter(pca_result[:, 0], pca_result[:, 1], c=clusters_pca, cmap='viridis', alpha=0.6)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} da variância)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} da variância)')
plt.title('Clusters no Espaço PCA')
plt.colorbar(scatter)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('pca_clusters.png', dpi=300, bbox_inches='tight')
plt.close()
print("Visualização salva como 'pca_clusters.png'")
print("Os grupos se separam de forma relativamente clara no espaço PCA.")

# 25. Regressão polinomial vs linear
print("\n25. Regressão polinomial vs linear:")
from sklearn.preprocessing import PolynomialFeatures

# Preparar dados
poly_data = df[['Global_active_power', 'Voltage']].dropna()
X_poly = poly_data[['Voltage']]
y_poly = poly_data['Global_active_power']

# Dividir dados
X_train_poly, X_test_poly, y_train_poly, y_test_poly = train_test_split(
    X_poly, y_poly, test_size=0.2, random_state=42
)

# Regressão Linear
lr_simple = LinearRegression()
lr_simple.fit(X_train_poly, y_train_poly)
y_pred_linear = lr_simple.predict(X_test_poly)
rmse_linear = np.sqrt(mean_squared_error(y_test_poly, y_pred_linear))

# Regressão Polinomial (grau 2)
poly_features = PolynomialFeatures(degree=2)
X_train_poly_features = poly_features.fit_transform(X_train_poly)
X_test_poly_features = poly_features.transform(X_test_poly)

lr_poly = LinearRegression()
lr_poly.fit(X_train_poly_features, y_train_poly)
y_pred_poly = lr_poly.predict(X_test_poly_features)
rmse_poly = np.sqrt(mean_squared_error(y_test_poly, y_pred_poly))

print(f"RMSE Regressão Linear: {rmse_linear:.4f}")
print(f"RMSE Regressão Polinomial: {rmse_poly:.4f}")
print(f"Melhoria: {((rmse_linear - rmse_poly) / rmse_linear * 100):.2f}%")

print("\n" + "="*60)
print("PARTE 3 – Novo dataset Appliances Energy Prediction")
print("="*60)

# 26. Carregamento e inspeção inicial
print("\n26. Carregamento e inspeção inicial do dataset Appliances:")
df_appliances = pd.read_csv('energydata_complete.csv')
print("Informações do dataset:")
print(df_appliances.info())
print("\nEstatísticas descritivas:")
print(df_appliances.describe())

# 27. Distribuição do consumo
print("\n27. Distribuição do consumo de Appliances:")
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(df_appliances['Appliances'], bins=50, alpha=0.7, edgecolor='black')
plt.title('Histograma - Consumo de Appliances')
plt.xlabel('Appliances (Wh)')
plt.ylabel('Frequência')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
df_appliances['date'] = pd.to_datetime(df_appliances['date'])
plt.plot(df_appliances['date'], df_appliances['Appliances'], alpha=0.7)
plt.title('Série Temporal - Consumo de Appliances')
plt.xlabel('Data')
plt.ylabel('Appliances (Wh)')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('appliances_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("Gráficos salvos como 'appliances_distribution.png'")
print("O consumo tende a se concentrar em valores baixos, com distribuição assimétrica.")

# 28. Correlações com variáveis ambientais
print("\n28. Correlações com variáveis ambientais:")
# Selecionar variáveis de temperatura e umidade
temp_humidity_vars = [col for col in df_appliances.columns if 'T' in col or 'RH' in col]
correlation_env = df_appliances[['Appliances'] + temp_humidity_vars].corr()['Appliances'].sort_values(key=abs, ascending=False)
print("Correlações com Appliances (ordenadas por valor absoluto):")
print(correlation_env.head(10))

# 29. Normalização dos dados
print("\n29. Normalização dos dados:")
# Selecionar apenas colunas numéricas (excluir 'date')
numeric_cols_app = df_appliances.select_dtypes(include=[np.number]).columns
scaler_app = MinMaxScaler()
df_appliances_normalized = df_appliances.copy()
df_appliances_normalized[numeric_cols_app] = scaler_app.fit_transform(df_appliances[numeric_cols_app])
print("Dados normalizados - primeiras 5 linhas:")
print(df_appliances_normalized[numeric_cols_app].head())

# 30. PCA
print("\n30. PCA no dataset Appliances:")
pca_app = PCA(n_components=2)
pca_result_app = pca_app.fit_transform(df_appliances_normalized[numeric_cols_app])

print("Variância explicada por cada componente:")
print(f"PC1: {pca_app.explained_variance_ratio_[0]:.4f}")
print(f"PC2: {pca_app.explained_variance_ratio_[1]:.4f}")
print(f"Total: {sum(pca_app.explained_variance_ratio_):.4f}")

# Plotar PCA
plt.figure(figsize=(10, 8))
plt.scatter(pca_result_app[:, 0], pca_result_app[:, 1], alpha=0.6)
plt.xlabel(f'PC1 ({pca_app.explained_variance_ratio_[0]:.2%} da variância)')
plt.ylabel(f'PC2 ({pca_app.explained_variance_ratio_[1]:.2%} da variância)')
plt.title('PCA - Dataset Appliances')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('appliances_pca.png', dpi=300, bbox_inches='tight')
plt.close()
print("PCA salvo como 'appliances_pca.png'")
print("Aparecem alguns agrupamentos naturais nos dados.")

# 31. Regressão Linear Múltipla
print("\n31. Regressão Linear Múltipla:")
# Preparar dados (usar dados normalizados)
X_app = df_appliances_normalized[numeric_cols_app].drop('Appliances', axis=1)
y_app = df_appliances_normalized['Appliances']

X_train_app, X_test_app, y_train_app, y_test_app = train_test_split(
    X_app, y_app, test_size=0.2, random_state=42
)

# Treinar modelo
lr_multiple = LinearRegression()
lr_multiple.fit(X_train_app, y_train_app)
y_pred_multiple = lr_multiple.predict(X_test_app)

r2_multiple = r2_score(y_test_app, y_pred_multiple)
rmse_multiple = np.sqrt(mean_squared_error(y_test_app, y_pred_multiple))

print(f"R²: {r2_multiple:.4f}")
print(f"RMSE: {rmse_multiple:.4f}")

# 32. Random Forest Regressor
print("\n32. Random Forest Regressor:")
rf_regressor = RandomForestRegressor(n_estimators=100, random_state=42)
rf_regressor.fit(X_train_app, y_train_app)
y_pred_rf = rf_regressor.predict(X_test_app)

r2_rf = r2_score(y_test_app, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test_app, y_pred_rf))

print(f"Random Forest - R²: {r2_rf:.4f}")
print(f"Random Forest - RMSE: {rmse_rf:.4f}")
print(f"Regressão Linear - R²: {r2_multiple:.4f}")
print(f"Regressão Linear - RMSE: {rmse_multiple:.4f}")
print(f"Melhoria do RF sobre LR: {((rmse_multiple - rmse_rf) / rmse_multiple * 100):.2f}%")

# 33. K-Means clustering
print("\n33. K-Means clustering:")
# Testar diferentes números de clusters
for n_clusters in [3, 4, 5]:
    kmeans_app = KMeans(n_clusters=n_clusters, random_state=42)
    clusters_app = kmeans_app.fit_predict(df_appliances_normalized[numeric_cols_app])
    
    print(f"\nClusters = {n_clusters}:")
    print("Distribuição dos clusters:")
    print(pd.Series(clusters_app).value_counts().sort_index())
    
    # Analisar perfis de consumo
    df_temp = df_appliances.copy()
    df_temp['Cluster'] = clusters_app
    cluster_profiles = df_temp.groupby('Cluster')['Appliances'].agg(['mean', 'std', 'count'])
    print("Perfis de consumo por cluster:")
    print(cluster_profiles)

# 34. Classificação binária
print("\n34. Classificação binária:")
# Criar variável binária
median_consumption = df_appliances['Appliances'].median()
df_appliances['High_Consumption'] = (df_appliances['Appliances'] > median_consumption).astype(int)

print(f"Mediana do consumo: {median_consumption:.2f} Wh")
print("Distribuição da variável binária:")
print(df_appliances['High_Consumption'].value_counts())

# Preparar dados para classificação
X_class = df_appliances_normalized[numeric_cols_app].drop('Appliances', axis=1)
y_class = df_appliances['High_Consumption']

X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(
    X_class, y_class, test_size=0.2, random_state=42
)

# Logistic Regression
log_reg = LogisticRegression(random_state=42, max_iter=1000)
log_reg.fit(X_train_class, y_train_class)
y_pred_log = log_reg.predict(X_test_class)

# Random Forest Classifier
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_train_class, y_train_class)
y_pred_rf_class = rf_classifier.predict(X_test_class)

print("\nResultados Logistic Regression:")
print(classification_report(y_test_class, y_pred_log))

print("\nResultados Random Forest Classifier:")
print(classification_report(y_test_class, y_pred_rf_class))

# 35. Avaliação de classificação
print("\n35. Avaliação de classificação:")

# Matriz de confusão - Logistic Regression
cm_log = confusion_matrix(y_test_class, y_pred_log)
print("Matriz de Confusão - Logistic Regression:")
print(cm_log)

# Matriz de confusão - Random Forest
cm_rf = confusion_matrix(y_test_class, y_pred_rf_class)
print("\nMatriz de Confusão - Random Forest:")
print(cm_rf)

# Visualizar matrizes de confusão
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(cm_log, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title('Matriz de Confusão - Logistic Regression')
axes[0].set_xlabel('Predito')
axes[0].set_ylabel('Real')

sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=axes[1])
axes[1].set_title('Matriz de Confusão - Random Forest')
axes[1].set_xlabel('Predito')
axes[1].set_ylabel('Real')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()
print("\nMatrizes de confusão salvas como 'confusion_matrices.png'")

# Análise de erros
print("\nAnálise de erros:")
print("Logistic Regression:")
print(f"Erro para baixo consumo (classe 0): {cm_log[0,1]} / {cm_log[0].sum()} = {cm_log[0,1]/cm_log[0].sum():.3f}")
print(f"Erro para alto consumo (classe 1): {cm_log[1,0]} / {cm_log[1].sum()} = {cm_log[1,0]/cm_log[1].sum():.3f}")

print("\nRandom Forest:")
print(f"Erro para baixo consumo (classe 0): {cm_rf[0,1]} / {cm_rf[0].sum()} = {cm_rf[0,1]/cm_rf[0].sum():.3f}")
print(f"Erro para alto consumo (classe 1): {cm_rf[1,0]} / {cm_rf[1].sum()} = {cm_rf[1,0]/cm_rf[1].sum():.3f}")

print("\n" + "="*80)
print("CHECKPOINT CONCLUÍDO COM SUCESSO!")
print("="*80)
print("\nTodos os 35 exercícios foram executados.")
print("Gráficos e visualizações foram salvos como arquivos PNG.")
print("Os modelos foram treinados e avaliados com métricas apropriadas.")

