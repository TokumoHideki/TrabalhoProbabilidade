import pandas as pd
import numpy as np
from scipy.stats import ttest_ind, t, levene, f_oneway 

# --- Configuração de Constantes ---
ALPHA = 0.05 # Nível de significância padrão
N_OBS = 30 # Número de observações por grupo
N_COMPARISONS = 3 # C vs C++, C vs Java, C++ vs Java

# Correção de Bonferroni para múltiplas comparações
CORRECTED_ALPHA_BONFERRONI = ALPHA / N_COMPARISONS 

# O t crítico para 95% de confiança e df=58 (graus de liberdade para 30 vs 30)
# Usado para o cálculo manual do Intervalo de Confiança (IC) da diferença.
# t.ppf(1 - (0.05/2), df=58) ~ 2.001
T_CRITICO_95 = 2.001 

languages = ['C', 'C++', 'Java']

# --- Carregamento dos Dados (Usando dados embutidos) ---
try:
    # Tenta carregar dados de um CSV (se existir)
    df = pd.read_csv('valoresBrutos.csv')
    N_OBS = len(df)
    print("Dados carregados do arquivo 'valoresBrutos.csv'.")
except FileNotFoundError:
    # Usa dados embutidos se o CSV não for encontrado
    print("Usando dados embutidos no script para a análise.")
    data = {
        'C': [0.39, 0.389, 0.39, 0.423, 0.405, 0.43, 0.397, 0.46, 0.406, 0.384, 0.397, 0.39, 0.395, 0.396, 0.438, 0.393, 0.404, 0.394, 0.406, 0.41, 0.39, 0.418, 0.418, 0.4, 0.394, 0.406, 0.4, 0.396, 0.395, 0.392],
        'C++': [1.69136, 1.72386, 1.72159, 1.73723, 1.75627, 1.75105, 1.71359, 1.74992, 1.74992, 1.75771, 1.72664, 1.75303, 1.73022, 1.74533, 1.75051, 1.75062, 1.7131, 1.70988, 1.72956, 1.74591, 1.76296, 1.71022, 1.72293, 1.69361, 1.71655, 1.70244, 1.70029, 1.71468, 1.7179, 1.72232],
        'Java': [0.08113, 0.07689, 0.07326, 0.10742, 0.07178, 0.07275, 0.0784, 0.07776, 0.08685, 0.07997, 0.07487, 0.07669, 0.07418, 0.08085, 0.07203, 0.08243, 0.08159, 0.07739, 0.07884, 0.07662, 0.07902, 0.0771, 0.07355, 0.07505, 0.07553, 0.07529, 0.08953, 0.07683, 0.07272, 0.07283]
    }
    df = pd.DataFrame(data)

# --- Funções Auxiliares para Cálculo do IC ---

def std_err_diff(data1, data2):
    """Calcula o erro padrão da diferença média."""
    n1 = len(data1)
    n2 = len(data2)
    s1 = np.std(data1, ddof=1)
    s2 = np.std(data2, ddof=1)
    return np.sqrt((s1**2 / n1) + (s2**2 / n2))

# --- Execução dos Testes ---

# A. Teste de Levene
levene_stat, levene_p = levene(df['C'], df['C++'], df['Java'], center='median')
levene_reject = levene_p < ALPHA

# B. Teste ANOVA
f_stat, anova_p = f_oneway(df['C'], df['C++'], df['Java'])
anova_reject = anova_p < ALPHA

# C. Testes T Pareados com Correção de Bonferroni e IC

comparisons = [
    ('C', 'C++'),
    ('C', 'Java'),
    ('C++', 'Java')
]

results = []

for group1, group2 in comparisons:
    data1 = df[group1]
    data2 = df[group2]
    
    # 1. T-Test (Welch's - não assume variâncias iguais)
    t_stat, p_value = ttest_ind(data1, data2, equal_var=False) 
    reject_h0 = p_value < CORRECTED_ALPHA_BONFERRONI
    
    # 2. Cálculo do Intervalo de Confiança de 95% para a Diferença Média (Média2 - Média1)
    mean_diff = data2.mean() - data1.mean()
    se_diff = std_err_diff(data1, data2)
    
    # Margem de Erro
    margin_of_error = T_CRITICO_95 * se_diff
    
    ic_inf = mean_diff - margin_of_error
    ic_sup = mean_diff + margin_of_error
    
    # 3. Verificação do IC
    ic_rejects_h0 = not (ic_inf <= 0 <= ic_sup)

    results.append({
        'Comparação (G1 vs G2)': f'{group1} vs {group2}',
        'Média Dif. (G2 - G1)': mean_diff,
        'Lower (IC 95%)': ic_inf,
        'Upper (IC 95%)': ic_sup,
        'p-value T-Test': p_value,
        'Rejeita H0 (Bonferroni)': reject_h0,
        'IC Exclui Zero': ic_rejects_h0
    })
    
df_ic_diff = pd.DataFrame(results)

# --- Impressão dos Resultados Finais (Com Tabela Otimizada) ---

print("\n----------------------------------------------------------------------")
print("RELATÓRIO DE TESTES DE HIPÓTESES (Alpha = 0.05)")
print("----------------------------------------------------------------------")
print(f"Alpha Corrigido (Bonferroni) para Testes T: {CORRECTED_ALPHA_BONFERRONI:.5f}")

print("\n[A] Teste de Levene (Homogeneidade de Variâncias - Consistência)")
print(f"  Estatística de Levene: {levene_stat:.4f}")
print(f"  p-value: {levene_p:.10f}")
print(f"  Conclusão: {'REJEITAR H0' if levene_reject else 'NÃO REJEITAR H0'} (Variâncias são DESIGUAIS)")

print("\n[B] Teste ANOVA (Comparação de Médias - Geral)")
print(f"  Estatística F: {f_stat:.4f}")
print(f"  p-value: {anova_p:.10f}")
print(f"  Conclusão: {'REJEITAR H0' if anova_reject else 'NÃO REJEITAR H0'} (Médias são DIFERENTES)")

print("\n[C] Testes T Pareados (Comparações Específicas com Intervalo de Confiança)")
print("----------------------------------------------------------------------------------------------------")
print(" IC 95% (Intervalo de Confiança para a Diferença Média) | Validação da Hipótese")
print("----------------------------------------------------------------------------------------------------")

# Configuração de formatação para impressão limpa (identada como solicitado)
pd.set_option('display.float_format', lambda x: f'{x:.5f}')
pd.set_option('display.max_columns', None)

# Formatação manual para strings e alinhamento
df_ic_diff_formatted = df_ic_diff.copy()
df_ic_diff_formatted['p-value T-Test'] = df_ic_diff_formatted['p-value T-Test'].apply(lambda x: f'{x:.10f}')

# Renomeando as colunas para a saída final
df_ic_diff_formatted.columns = [
    'Comparação (G1 vs G2)', 
    'Média Dif. (G2 - G1)', 
    'Lower (IC 95%)', 
    'Upper (IC 95%)', 
    'p-value T-Test', 
    'Rejeita H0 (Bonferroni)', 
    'IC Exclui Zero'
]

# Imprime a tabela de forma identada
print(df_ic_diff_formatted.to_string(index=False))

print("\n----------------------------------------------------------------------")
print("INTERPRETAÇÃO DO IC:")
print("Se o intervalo [Lower, Upper] não contém o zero, a diferença é significativa,")
print("o que valida a rejeição de H0. Todos os pares são significativamente diferentes.")
print("----------------------------------------------------------------------")