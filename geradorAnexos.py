import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import shapiro, kstest, anderson, lognorm, norm, weibull_min, t, gamma, expon

# --- Configuração Inicial ---
# Configurações de visualização
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
ALPHA = 0.05 # Nível de significância
# Graus de Liberdade (df) para N=30 e teste t de Student (n-1)
DF_T = 29
# Valor crítico t de Student para 95% de confiança (bilateral, df=29)
T_CRITICO_95 = 2.045 

# Mapeamento das Distribuições Recomendadas
# Usado para os cálculos de IC e Probabilidade Preditiva
DISTRIBUICAO_RECOMENDADA = {
    'C': 'Gamma',
    'C++': 'Normal',
    'Java': 'Gamma'
}

# Carregar os dados (utilizando dados embutidos)
try:
    # OBS: O arquivo 'valoresBrutos.csv' deve estar no mesmo diretório de execução.
    df = pd.read_csv('valoresBrutos.csv')
    languages = ['C', 'C++', 'Java'] # Colunas de interesse
    N_OBS = len(df)
    print("Dados carregados com sucesso.")
except FileNotFoundError:
    # Recriação do DataFrame com os dados fornecidos pelo usuário, caso o CSV não exista.
    print("ATENÇÃO: 'valoresBrutos.csv' não encontrado. Usando dados embutidos no script.")
    data = {
        'C': [0.39, 0.389, 0.39, 0.423, 0.405, 0.43, 0.397, 0.46, 0.406, 0.384, 0.397, 0.39, 0.395, 0.396, 0.438, 0.393, 0.404, 0.394, 0.406, 0.41, 0.39, 0.418, 0.418, 0.4, 0.394, 0.406, 0.4, 0.396, 0.395, 0.392],
        'C++': [1.69136, 1.72386, 1.72159, 1.73723, 1.75627, 1.75105, 1.71359, 1.74992, 1.74992, 1.75771, 1.72664, 1.75303, 1.73022, 1.74533, 1.75051, 1.75062, 1.7131, 1.70988, 1.72956, 1.74591, 1.76296, 1.71022, 1.72293, 1.69361, 1.71655, 1.70244, 1.70029, 1.71468, 1.7179, 1.72232],
        'Java': [0.08113, 0.07689, 0.07326, 0.10742, 0.07178, 0.07275, 0.0784, 0.07776, 0.08685, 0.07997, 0.07487, 0.07669, 0.07418, 0.08085, 0.07203, 0.08243, 0.08159, 0.07739, 0.07884, 0.07662, 0.07902, 0.0771, 0.07355, 0.07505, 0.07553, 0.07529, 0.08953, 0.07683, 0.07272, 0.07283]
    }
    df = pd.DataFrame(data)
    languages = ['C', 'C++', 'Java']
    N_OBS = len(df)
    
# --- 1. Estatísticas Descritivas ---
print("\n--- 1. Estatísticas Descritivas (s) ---")
descriptive_stats = df.describe().transpose()
descriptive_stats['Variância'] = descriptive_stats['std'] ** 2
descriptive_stats['Skewness'] = df[languages].skew()
descriptive_stats['Kurtosis'] = df[languages].kurt()
descriptive_stats['CV (%)'] = (descriptive_stats['std'] / descriptive_stats['mean']) * 100
descriptive_stats = descriptive_stats[['count', 'mean', 'Variância', 'std', 'CV (%)', 'Skewness', 'Kurtosis', 'min', '25%', '75%', 'max']]
print(descriptive_stats.round(4))

# --- 2. Análise de Correlação (Série Temporal) ---
print("\n--- 2. Análise de Correlação (Tempo vs. Tentativa) ---")
df['Tentativas'] = np.arange(1, N_OBS + 1)
correlation_results = {}
for col in languages:
    # Correlação para verificar se o tempo muda ao longo das tentativas (sem tendência)
    correlation = df['Tentativas'].corr(df[col], method='pearson')
    correlation_results[col] = correlation
print(pd.Series(correlation_results).rename("Correlação de Pearson (r)").round(4))

# --- 3. Testes de Normalidade e Adesão de Distribuição (Mantidos) ---
print("\n--- 3. Testes de Adesão de Distribuição (Alfa = 0.05) ---")

# a) Teste de Shapiro-Wilk (Normalidade)
shapiro_results = {}
for lang in languages:
    statistic, p_value = shapiro(df[lang])
    shapiro_results[lang] = p_value
print("\nTeste de Shapiro-Wilk (p-value - Normalidade):")
print(pd.Series(shapiro_results).round(4))


# b) Teste de Adesão (KS e AD) - Candidatos Iniciais (Log-Normal, Normal, Weibull)
distribution_test_results = {}

for lang in languages:
    data_lang = df[lang].values
    
    # K-S (Lilliefors-modificado) com parâmetros ajustados
    if lang == 'C++':
        dist_ks = 'Normal'
        params_ks = norm.fit(data_lang)
        ks_stat, p_value_ks = kstest(data_lang, 'norm', args=params_ks)
        
    elif lang == 'C':
        dist_ks = 'Log-Normal'
        params_ks = lognorm.fit(data_lang, floc=0)
        ks_stat, p_value_ks = kstest(data_lang, 'lognorm', args=params_ks)
        
    elif lang == 'Java':
        dist_ks = 'Weibull' 
        params_ks = weibull_min.fit(data_lang, floc=0) 
        ks_stat, p_value_ks = kstest(data_lang, 'weibull_min', args=params_ks)
        
    ks_status = "ADESÃO" if p_value_ks > ALPHA else "NÃO ADESÃO"

    # Teste A-D (Anderson-Darling)
    if lang == 'C++':
        result_ad = anderson(data_lang, dist='norm')
        ad_distribution = 'Normal'
    else: 
        log_data = np.log(data_lang)
        result_ad = anderson(log_data, dist='norm')
        ad_distribution = 'Log-Normal (via log)'
        
    ad_critical_value = result_ad.critical_values[2] 
    ad_status = "NÃO ADESÃO" if result_ad.statistic > ad_critical_value else "ADESÃO"

    distribution_test_results[lang] = {
        'Dist. KS': dist_ks, 
        'p-value KS': p_value_ks, 
        'Conclusão KS': ks_status,
        'Dist. AD': ad_distribution,
        'Stat AD': result_ad.statistic,
        'Crit. AD (5%)': ad_critical_value,
        'Conclusão AD': ad_status
    }

print("\nResultados Detalhados dos Testes de Adesão (KS e AD) - Candidatos Iniciais:")
df_dist_tests = pd.DataFrame(distribution_test_results).transpose()
print(df_dist_tests.round(4))


# c) Teste de Adesão Adicional (Gamma e Exponencial) - Novos Testes
gamma_test_results = {}

print("\nResultados Adicionais (Teste K-S para Gamma e Exponencial):")
for lang in languages:
    data_lang = df[lang].values
    
    # Teste para Distribuição Gamma
    params_gamma = gamma.fit(data_lang, floc=0)
    ks_stat_gamma, p_value_gamma = kstest(data_lang, 'gamma', args=params_gamma)
    ks_status_gamma = "ADESÃO" if p_value_gamma > ALPHA else "NÃO ADESÃO"
    
    # Teste para Distribuição Exponencial
    params_expon = expon.fit(data_lang, floc=0)
    ks_stat_expon, p_value_expon = kstest(data_lang, 'expon', args=params_expon)
    ks_status_expon = "ADESÃO" if p_value_expon > ALPHA else "NÃO ADESÃO"

    gamma_test_results[lang] = {
        'Dist. Gamma (KS)': 'Gamma', 
        'p-value Gamma': p_value_gamma, 
        'Conclusão Gamma': ks_status_gamma,
        'Dist. Expon. (KS)': 'Exponencial',
        'p-value Expon.': p_value_expon,
        'Conclusão Expon.': ks_status_expon,
    }

df_gamma_tests = pd.DataFrame(gamma_test_results).transpose()
print(df_gamma_tests.round(4))

# --- 4. Intervalos de Confiança (IC 95%) para a Média ---
print("\n--- 4. Intervalos de Confiança (IC 95%) para a Média (T-Student) ---")
# Cálculo de IC com T-Student é mantido como o padrão mais robusto para a média, 
# mesmo quando a distribuição é não-Normal, devido ao Teorema do Limite Central.
ic_results = {}

for lang in languages:
    mean_val = descriptive_stats.loc[lang, 'mean']
    std_val = descriptive_stats.loc[lang, 'std']
    
    # Erro Padrão da Média (Standard Error of the Mean - SEM)
    sem = std_val / np.sqrt(N_OBS) 
    
    # Margem de Erro (ME) usando o valor t crítico
    me = T_CRITICO_95 * sem
    
    ic_inf = mean_val - me
    ic_sup = mean_val + me
    
    ic_results[lang] = {'Média': mean_val, 'Erro Padrão': sem, 'ME (95%)': me, 'IC Inf': ic_inf, 'IC Sup': ic_sup}

df_ic = pd.DataFrame(ic_results).transpose()
print(df_ic.round(5))


# --- 5. Análise de Probabilidade Preditiva (Com Distribuições Recomendadas) ---
print(f"\n--- 5. Análise de Probabilidade Preditiva (Baseada em {DISTRIBUICAO_RECOMENDADA}) ---")
prob_pred_results = {}
q3_values = descriptive_stats['75%']

for lang in languages:
    data_lang = df[lang].values
    mean_val = descriptive_stats.loc[lang, 'mean']
    q3_val = q3_values.loc[lang]
    modelo_usado = DISTRIBUICAO_RECOMENDADA[lang]
    
    if modelo_usado == 'Normal':
        # C++: Normal
        params = norm.fit(data_lang)
        prob_lt_mean = norm.cdf(mean_val, *params)
        prob_gt_q3 = norm.sf(q3_val, *params)
        
    elif modelo_usado == 'Gamma':
        # C e Java: Gamma
        params = gamma.fit(data_lang, floc=0)
        prob_lt_mean = gamma.cdf(mean_val, *params)
        prob_gt_q3 = gamma.sf(q3_val, *params)
        
    else:
        # Caso de fallback, deve ser evitado se as 3 distribuições forem bem definidas
        prob_lt_mean = np.nan
        prob_gt_q3 = np.nan
        
    prob_pred_results[lang] = {
        'P(X < Média)': prob_lt_mean, 
        'P(X > Q3)': prob_gt_q3, 
        'Modelo': modelo_usado
    }

df_prob_pred = pd.DataFrame(prob_pred_results).transpose()
print("\nProbabilidade de P < Média e P > Q3 (Modelos Ajustados):")
print(df_prob_pred.round(4))


# --- 6. Geração de Gráficos (Box Plot em conjunto) ---
plt.figure(figsize=(10, 6))
# Box Plot para comparar a distribuição dos tempos
sns.boxplot(data=df[languages], palette="viridis")
plt.title('Comparação da Distribuição dos Tempos de Execução (512x512)', fontsize=14)
plt.ylabel('Tempo de Execução (segundos)', fontsize=12)
plt.xlabel('Linguagem de Programação', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('box_plot_execution_times_conjunto.png')
plt.close()

# --- 7. Geração de Gráficos Separados (Box Plots Individuais) ---
for lang in languages:
    plt.figure(figsize=(8, 5))
    # Box Plot para visualizar a distribuição e outliers de forma isolada
    sns.boxplot(y=df[lang], color=sns.color_palette("viridis")[languages.index(lang)])
    plt.title(f'Distribuição (Box Plot) de Tempos de Execução - {lang}', fontsize=14)
    plt.ylabel('Tempo de Execução (segundos)', fontsize=12)
    plt.xlabel(lang, fontsize=12) # Usa o nome da linguagem como rótulo X
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(f'boxplot_{lang}.png')
    plt.close()

# --- 8. Geração de Gráficos Separados (Histogramas) ---
for lang in languages:
    plt.figure(figsize=(8, 5))
    # Histograma com curva de densidade (KDE)
    sns.histplot(df[lang], kde=True, bins=5)
    plt.title(f'Distribuição de Tempos de Execução - {lang}', fontsize=14)
    plt.xlabel('Tempo de Execução (segundos)', fontsize=12)
    plt.ylabel('Frequência', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(f'histogram_{lang}.png')
    plt.close()

# --- 9. Geração de Gráficos Separados (Série Temporal) ---
for lang in languages:
    plt.figure(figsize=(8, 5))
    # Gráfico de linha para visualizar a variação dos tempos ao longo das tentativas
    sns.lineplot(x='Tentativas', y=lang, data=df, marker='o')
    plt.title(f'Série Temporal dos Tempos de Execução - {lang}', fontsize=14)
    plt.xlabel('Tentativa', fontsize=12)
    plt.ylabel('Tempo de Execução (segundos)', fontsize=12)
    plt.grid(axis='both', linestyle='--', alpha=0.7)
    plt.savefig(f'timeseries_{lang}.png')
    plt.close()


print("\nAnálise completa concluída. Os cálculos de probabilidade preditiva agora usam as distribuições Gamma (C e Java) e Normal (C++).")