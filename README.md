# Projeto Avaliativo — Previsão de Churn em E-commerce

Projeto avaliativo do Módulo 1 de **Machine Learning e Visão Computacional** (SCTEC). Pipeline preditivo completo — da análise exploratória ao veredito de negócios — para prever **churn de clientes** em um aplicativo de e-commerce, comparando **KNN** e **Árvore de Decisão**.

## 1. O Problema de Negócio

Um aplicativo de vendas precisa prever quais clientes estão prestes a **abandonar a plataforma** (`Churn = 1`) para oferecer cupons preventivos de retenção antes que eles saiam.

O dilema financeiro central do projeto:

- **Falso Positivo (FP):** oferecer cupom a um cliente que já ia continuar comprando → custo pequeno e previsível (o valor do cupom).
- **Falso Negativo (FN):** não identificar um cliente que vai sair → perda **definitiva** do cliente e de toda a sua receita futura, sem chance de reação.

Como o FN é o erro mais caro, o modelo ideal para este problema é o que **maximiza o recall da classe Churn**, mesmo aceitando mais falsos positivos.

## 2. Estrutura do Projeto

```
├── data/
│   └── ecommerce_churn.csv        # base de dados (não versionada — ver seção 4)
├── src/
│   ├── eda.py                     # Fase 1 — Análise Exploratória de Dados
│   ├── data_prep.py               # Fase 2 — Tratamento e Limpeza
│   ├── feature_engineering.py     # Fase 3 — Coluna calculada
│   ├── model_prep.py              # Fase 4 — Encoding, split, SMOTE e escalonamento
│   ├── modelagem.py               # Fase 5 — Otimização de hiperparâmetros e overfitting
│   └── avaliacao.py               # Fase 6 — Avaliação final e matrizes de confusão
├── projeto_avaliativo_ml_sctec.ipynb   # notebook principal com todas as fases e justificativas
├── requirements.txt
└── README.md
```

O notebook orquestra o pipeline e concentra as **justificativas textuais de cada decisão**; os módulos em `src/` concentram a lógica em funções documentadas.

## 3. Dicionário de Dados

Base com **5.630 clientes e 20 colunas** (mais 1 coluna criada no projeto).

| Coluna | Descrição |
|---|---|
| `CustomerID` | Identificador único do cliente (removido na modelagem — não é preditor) |
| `Churn` | **Variável alvo**: 1 = cliente abandonou a plataforma, 0 = permaneceu |
| `Tenure` | Tempo de relacionamento do cliente com a plataforma (meses) |
| `PreferredLoginDevice` | Dispositivo preferido de login (celular, computador) |
| `CityTier` | Porte da cidade do cliente (1, 2 ou 3) |
| `WarehouseToHome` | Distância entre o armazém e a casa do cliente |
| `PreferredPaymentMode` | Forma de pagamento preferida (cartão, débito, COD etc.) |
| `Gender` | Gênero do cliente |
| `HourSpendOnApp` | Horas gastas no aplicativo |
| `NumberOfDeviceRegistered` | Quantidade de dispositivos cadastrados |
| `PreferedOrderCat` | Categoria de produto mais pedida no último mês |
| `SatisfactionScore` | Nota de satisfação do cliente (1 a 5) |
| `MaritalStatus` | Estado civil |
| `NumberOfAddress` | Quantidade de endereços cadastrados |
| `Complain` | Registrou reclamação no último mês (1 = sim, 0 = não) |
| `OrderAmountHikeFromlastYear` | Aumento percentual do valor de pedidos vs. ano anterior |
| `CouponUsed` | Cupons utilizados no último mês |
| `OrderCount` | Pedidos realizados no último mês |
| `DaySinceLastOrder` | Dias desde o último pedido |
| `CashbackAmount` | Valor médio de cashback recebido |
| `cashback_por_pedido` | **Coluna criada (Fase 3)**: `CashbackAmount / OrderCount` — valor médio de cashback que o cliente recebe por pedido, com proteção contra divisão por zero |

## 4. Como Executar

**Pré-requisito:** Python 3.10+

```bash
# 1. Clone o repositório
git clone <url-do-repositorio>
cd projeto-avaliativo-ml-sctec

# 2. Crie e ative um ambiente virtual
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

# 3. Instale as dependências
pip install -r requirements.txt
```

**Base de dados:** o CSV não é versionado no repositório. Baixe a base em:

> https://drive.google.com/file/d/1Gcdv7zg4BDquToRBdRwIDksHicJPO0dd/view?usp=sharing

e salve o arquivo como `data/ecommerce_churn.csv`.

Por fim, abra o notebook e execute as células em ordem (Restart & Run All):

```bash
jupyter notebook projeto_avaliativo_ml_sctec.ipynb
```

Bibliotecas principais: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`.

## 5. Resumo Executivo

### Principais insights da EDA

- **Base desbalanceada:** 83,2% dos clientes não deram churn vs. 16,8% que deram — exigiu balanceamento com **SMOTE aplicado somente no treino**, para evitar vazamento de dados (data leakage).
- **Nulos em 7 colunas** (4,5% a 5,5% cada, ex.: `Tenure`, `DaySinceLastOrder`, `CouponUsed`): imputados com a **mediana**, pois as distribuições têm cauda longa e a média seria distorcida pelos outliers.
- **Outliers em `Tenure` e `WarehouseToHome`** (máximos ~4x acima do 3º quartil): tratados com **clipping nos percentis 1%/99%**, preservando os clientes como registros válidos e protegendo o cálculo de distâncias do KNN — a Árvore de Decisão é naturalmente robusta a eles.
- **Categorias duplicadas por digitação** (`CC` = `Credit Card`, `COD` = `Cash on Delivery`, `Mobile` = `Mobile Phone`): unificadas antes do encoding.
- **`Tenure` tem correlação negativa com churn**: quanto mais tempo de casa, menor a chance de o cliente sair.

### Resultados dos modelos (conjunto de teste, 1.126 clientes)

| Métrica | KNN (K=3) | Árvore (max_depth=7) |
|---|---|---|
| Acurácia | 0,89 | 0,88 |
| Recall — classe Churn | **0,96** | 0,72 |
| Precisão — classe Churn | 0,61 | 0,64 |
| F1 — classe Churn | 0,74 | 0,68 |
| Falsos Negativos (clientes perdidos sem ação) | **7** | 53 |
| Falsos Positivos (cupons desnecessários) | 119 | 78 |

O diagnóstico de overfitting comparou treino × teste em 4 valores de K (3, 5, 7, 9) e 4 profundidades de árvore (3, 5, 7, None). A árvore sem limite de profundidade atingiu 100% no treino — sinal clássico de memorização — e por isso `max_depth=7` foi escolhida como configuração de equilíbrio.

### Veredito: KNN (K=3) recomendado para produção

O KNN identifica **96% dos clientes que realmente vão dar churn**, deixando escapar apenas 7 clientes contra 53 da Árvore (7,5x menos falsos negativos). Como o falso negativo é o erro financeiramente irreversível (perda definitiva do cliente), e o custo do falso positivo é apenas um cupom de desconto, o KNN é a escolha estrategicamente correta para o negócio — mesmo não tendo a maior precisão. O custo extra da escolha é operacional e previsível: ~119 cupons enviados a clientes que não sairiam.
