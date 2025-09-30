import gradio as gr
import joblib
import pandas as pd
import numpy as np

# --- DEFINIÇÕES DE PRÉ-PROCESSAMENTO (IDÊNTICAS AO TREINAMENTO) ---

# Mapeamento Ordinal
escolaridade_order = {'Fundamental': 1, 'Médio': 2, 'Técnico': 3, 'Superior': 4, 'Pós': 5, 'Mestrado': 6, 'Doutorado': 7}

# Colunas que foram One-Hot Encoded (Necessário para montar o vetor de features)
OHE_FEATURE_NAMES = [
    'Idade', 'Anos_Experiencia', 'Escolaridade_Encoded',
    # Regiao
    'Regiao_Nordeste', 'Regiao_Norte', 'Regiao_Sudeste', 'Regiao_Sul',
    # Profissao
    'Profissao_Analista de Dados', 'Profissao_Arquiteto', 'Profissao_Cientista', 'Profissao_Consultor',
    'Profissao_Designer', 'Profissao_Engenheiro', 'Profissao_Enfermeiro', 'Profissao_Gerente',
    'Profissao_Motorista', 'Profissao_Pesquisador', 'Profissao_Policial', 'Profissao_Professor',
    'Profissao_Programador', 'Profissao_Técnico', 'Profissao_Vendedor', 'Profissao_Outro',
    # Segunda Lingua
    'Segunda_Lingua_Alemão', 'Segunda_Lingua_Espanhol', 'Segunda_Lingua_Francês', 'Segunda_Lingua_Nenhuma',
    # Terceira Lingua
    'Terceira_Lingua_Alemão', 'Terceira_Lingua_Espanhol', 'Terceira_Lingua_Italiano', 'Terceira_Lingua_Nenhuma', 'Terceira_Lingua_Outra'
]
# NOTA: O modelo foi treinado com drop_first=True, mas para a previsão, a feature de referência (que foi dropada) 
# é representada por zeros em todas as demais colunas do grupo OHE.

# --- 3. CARREGAMENTO DO MODELO E FUNÇÃO DE PREVISÃO ---

# Carregar o modelo treinado
model = joblib.load('modelo_salarios_br.joblib')
MEDIAN_IDADE = 41.0 # Usado para NaNs
MEDIAN_EXPERIENCIA = 19.0 # Usado para NaNs

def prever_salario(idade, experiencia, escolaridade, regiao, profissao, seg_lingua, ter_lingua):
    
    # 1. Pré-processamento e criação do vetor de entrada
    
    # Inicializa um vetor de features zerado (com o tamanho exato de X_train)
    input_data = pd.Series(0, index=OHE_FEATURE_NAMES)
    
    # Preenchimento de Features Numéricas e Ordinais
    input_data['Idade'] = idade if idade is not None else MEDIAN_IDADE
    input_data['Anos_Experiencia'] = experiencia if experiencia is not None else MEDIAN_EXPERIENCIA
    input_data['Escolaridade_Encoded'] = escolaridade_order.get(escolaridade, 1) # Default para Fundamental

    # Preenchimento das Features One-Hot (ex: Regiao_Sudeste=1)
    if f'Regiao_{regiao}' in OHE_FEATURE_NAMES:
        input_data[f'Regiao_{regiao}'] = 1
    
    if f'Profissao_{profissao}' in OHE_FEATURE_NAMES:
        input_data[f'Profissao_{profissao}'] = 1
        
    if f'Segunda_Lingua_{seg_lingua}' in OHE_FEATURE_NAMES:
        input_data[f'Segunda_Lingua_{seg_lingua}'] = 1
        
    if f'Terceira_Lingua_{ter_lingua}' in OHE_FEATURE_NAMES:
        input_data[f'Terceira_Lingua_{ter_lingua}'] = 1

    # Transforma a Series em DataFrame e depois em array 2D
    X_input = input_data.to_frame().T
    
    # 2. Previsão
    previsao_capped = model.predict(X_input)[0]
    
    # 3. Formatação da saída
    return f"A Previsão Salarial (Capped) é: R$ {previsao_capped:.2f}"

# --- 4. CRIAÇÃO DA INTERFACE GRADIO ---

# Definir as listas de opções para os menus dropdown
ESCOLA_OPTIONS = list(escolaridade_order.keys())
REGIAO_OPTIONS = ['Nordeste', 'Norte', 'Sudeste', 'Sul', 'Centro-Oeste']
PROFISSAO_OPTIONS = ['Analista de Dados', 'Arquiteto', 'Cientista', 'Consultor',
                     'Designer', 'Engenheiro', 'Enfermeiro', 'Gerente',
                     'Motorista', 'Pesquisador', 'Policial', 'Professor',
                     'Programador', 'Técnico', 'Vendedor', 'Outro'] # Incluindo a base dropada

LINGUA_OPTIONS = ['Inglês', 'Espanhol', 'Francês', 'Alemão', 'Nenhuma', 'Outra'] # Incluindo a base dropada

# Definir os componentes de entrada
inputs = [
    gr.Slider(minimum=18, maximum=65, label="Idade"),
    gr.Slider(minimum=0, maximum=40, label="Anos de Experiência"),
    gr.Dropdown(ESCOLA_OPTIONS, label="Escolaridade", value="Superior"),
    gr.Dropdown(REGIAO_OPTIONS, label="Região", value="Sudeste"),
    gr.Dropdown(PROFISSAO_OPTIONS, label="Profissão", value="Cientista"),
    gr.Dropdown(LINGUA_OPTIONS, label="Segunda Língua", value="Inglês"),
    gr.Dropdown(LINGUA_OPTIONS, label="Terceira Língua", value="Nenhuma"),
]

# Criação da interface
gr.Interface(
    fn=prever_salario,
    inputs=inputs,
    outputs="text",
    title="Pipeline ML Salarial - Previsão de Renda",
    description="Modelo Gradient Boosting treinado com dados salariais brasileiros. Nota: O modelo prevê o Salário Capped (limite superior a R$ 26.097,26).",
    live=True
).launch()