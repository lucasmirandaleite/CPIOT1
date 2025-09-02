RM:555161 Lucas Miranda Leite
RM:555873 Guilherme Damasio Roselli
RM:554681 Gusthavo Daniel De Souza


# 📊 Análise de Consumo Elétrico Residencial

Este projeto realiza a análise de um grande dataset de consumo de energia elétrica residencial, aplicando técnicas de amostragem, visualização estatística e aprendizado de máquina (clustering com K-Means).  

## 🎯 Objetivo
Explorar e compreender padrões de consumo de energia elétrica domiciliar, utilizando o dataset `household_power_consumption_fixed.csv`, que contém milhões de registros de variáveis elétricas como potência ativa, tensão, corrente e submedições de consumo.

## 📂 Estrutura do Projeto
- `analise_consumo_eletrico.ipynb` → Notebook principal com toda a análise exploratória e clustering.  
- `household_power_consumption_fixed.csv` → Base de dados corrigida utilizada para análise.  
- `cpiot.ows` → Workflow do Orange Data Mining com os experimentos configurados.  
- `README.md` → Documento descritivo da entrega (este arquivo).  

## 🔎 Etapas da Análise
1. **Importação e exploração inicial dos dados**  
   - 2.075.259 registros  
   - 9 variáveis  

2. **Amostragem (1% dos dados)**  
   - A amostra preserva as distribuições da base completa.  

3. **Distribuição do consumo (`Global_active_power`)**  
   - Predominantemente concentrado em valores baixos.  
   - Presença de cauda longa à direita (alguns registros de alto consumo).  

4. **Relação entre variáveis (`Voltage` × `Global_intensity`)**  
   - Não há correlação linear clara.  
   - Grande dispersão de pontos.  

5. **Clustering com K-Means (k=3)**  
   - **Cluster C3 (verde):** baixo consumo geral.  
   - **Cluster C1 (azul):** consumo concentrado em `Sub_metering_2`.  
   - **Cluster C2 (vermelho):** consumo concentrado em `Sub_metering_1`.  

## 🛠️ Ferramentas Utilizadas
- **Python (Jupyter Notebook)** → Pandas, NumPy, Scikit-learn, Matplotlib/Seaborn.  
- **Orange Data Mining** → Workflow visual para análise de dados e clustering.  
- **Dataset**: Household Power Consumption Dataset.  

## ▶️ Como Executar
1. Clone ou baixe este repositório.  
2. Abra o arquivo `analise_consumo_eletrico.ipynb` no Jupyter Notebook.  
3. Certifique-se de que as bibliotecas necessárias estão instaladas:  
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```  
4. Execute as células do notebook para reproduzir as análises.  
5. Opcional: abra o workflow `cpiot.ows` no **Orange Data Mining**.  

## 📈 Resultados
- O consumo elétrico é majoritariamente baixo, mas apresenta picos ocasionais.  
- A análise de clusters revelou **três perfis de consumo distintos**, úteis para estudos de eficiência energética.  
