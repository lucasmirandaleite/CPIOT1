Nome:Lucas miranda leite rm:555161
Guilherme Damásio Roselli rm:555873
Gusthavo daniel de souza rm:554681

# 🧠 Checkpoint 01 -- Data Science e Machine Learning

Este projeto implementa os **35 exercícios solicitados** no Checkpoint
de Data Science e Machine Learning em Python.\
O objetivo é explorar, limpar, analisar e modelar dados de consumo de
energia elétrica e prever o consumo de aparelhos eletrodomésticos usando
técnicas estatísticas e de machine learning.

------------------------------------------------------------------------

## 📊 **Datasets Utilizados**

-   **Individual Household Electric Power Consumption**
    -   Arquivo: `household_power_consumption.txt`\
    -   Contém medições de potência ativa, reativa, tensão e
        sub-meterings de uma residência ao longo do tempo.
-   **Appliances Energy Prediction**
    -   Arquivo: `energydata_complete.csv`\
    -   Dados de consumo de energia de eletrodomésticos, variáveis
        ambientais (temperatura, umidade) e condições climáticas.

------------------------------------------------------------------------

## 🛠️ **Tecnologias e Bibliotecas**

-   **Linguagem:** Python 3\
-   **Bibliotecas:**
    -   `pandas`, `numpy` -- manipulação e análise de dados\
    -   `matplotlib`, `seaborn` -- visualizações\
    -   `scikit-learn` -- normalização, clustering (K-Means), PCA,
        regressão linear/polinomial, Random Forest, classificação
        binária\
    -   `statsmodels` -- decomposição de séries temporais e
        autocorrelação

------------------------------------------------------------------------

## 📌 **Principais Funcionalidades**

-   **Limpeza e preparação dos dados**
    -   Conversão de datas, tratamento de valores ausentes, criação de
        novas features (ex.: `Day_of_Week`, `Total_Sub_metering`)
-   **Análises exploratórias**
    -   Consumo diário, semanal, mensal e comparações entre dias úteis e
        finais de semana\
    -   Histogramas, séries temporais e matrizes de correlação
-   **Visualizações geradas (salvas em PNG)**
    -   Gráficos de linhas, histogramas, séries temporais, heatmaps, PCA
        e matrizes de confusão
-   **Modelagem Estatística e de Machine Learning**
    -   Regressão linear simples e múltipla
    -   Regressão polinomial vs. linear
    -   Random Forest Regressor e Classifier
    -   K-Means clustering para segmentação de dias e perfis de consumo
    -   PCA para redução de dimensionalidade
-   **Classificação Binária**
    -   Predição de alto vs. baixo consumo de energia (Logistic
        Regression e Random Forest Classifier)
    -   Avaliação com métricas de precisão, recall, F1-score e matrizes
        de confusão

------------------------------------------------------------------------

## 📂 **Saídas Geradas**

Durante a execução, os seguintes arquivos são gerados:

-   `global_active_power_daily.png` -- variação da potência ativa em um
    dia\
-   `voltage_histogram.png` -- histograma da tensão\
-   `correlation_matrix.png` -- heatmap de correlação\
-   `voltage_timeseries_2008.png` -- série temporal de tensão em 2008\
-   `time_series_decomposition.png` -- decomposição de série temporal\
-   `pca_clusters.png` -- clusters no espaço PCA\
-   `appliances_distribution.png` -- histogramas e séries temporais do
    dataset Appliances\
-   `appliances_pca.png` -- PCA do dataset Appliances\
-   `confusion_matrices.png` -- matrizes de confusão para classificação

------------------------------------------------------------------------

## 🚀 **Como Executar**

No PowerShell:

``` powershell
Invoke-WebRequest -Uri https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip -OutFile household_power_consumption.zip
Invoke-WebRequest -Uri https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip -OutFile "appliances+energy+prediction.zip"
Expand-Archive -Path household_power_consumption.zip -DestinationPath .
Expand-Archive -Path "appliances+energy+prediction.zip" -DestinationPath .
ls
python checkpoint_data_science.py
```

Os resultados serão exibidos no console e os gráficos serão salvos em
arquivos PNG na pasta do projeto.

------------------------------------------------------------------------

## 📈 **Resultados**

-   Conclusão dos 35 exercícios propostos com sucesso.\
-   Criação de modelos preditivos para consumo de energia e avaliação de
    métricas de performance.\
-   Visualizações completas para análise exploratória e interpretação de
    padrões de consumo.
