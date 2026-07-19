import numpy as np
import matplotlib.pyplot as plt


def checar_risco_divisao_zero(df, coluna_divisor):
    """
    Antes de qualquer divisão, verifica se existe valor 0 no divisor.
    Dividir por 0 não gera erro em pandas, gera 'inf' silenciosamente —
    e isso contaminaria o modelo sem avisar.
    """
    zeros = (df[coluna_divisor] == 0).sum()
    print(f"Valores igual a 0 em '{coluna_divisor}': {zeros}")
    return zeros


def criar_cashback_por_pedido(df):
    """
    Cria a coluna cashback_por_pedido = CashbackAmount / OrderCount.
    Pressupõe que CashbackAmount e OrderCount já estão sem nulos
    (tratados na Fase 2). Trata OrderCount = 0 substituindo por NaN
    antes da divisão, e depois preenche o resultado com 0 (cliente
    sem nenhum pedido não gera cashback por pedido).
    """
    df_novo = df.copy()

    nulos_cashback = df_novo["CashbackAmount"].isnull().sum()
    nulos_ordercount = df_novo["OrderCount"].isnull().sum()
    print(f"Nulos em CashbackAmount: {nulos_cashback}")
    print(f"Nulos em OrderCount: {nulos_ordercount}")

    zeros = checar_risco_divisao_zero(df_novo, "OrderCount")

    divisor_seguro = df_novo["OrderCount"].replace(0, np.nan)

    df_novo["cashback_por_pedido"] = df_novo["CashbackAmount"] / divisor_seguro

    df_novo["cashback_por_pedido"] = df_novo["cashback_por_pedido"].fillna(0)

    infs = np.isinf(df_novo["cashback_por_pedido"]).sum()
    nans_finais = df_novo["cashback_por_pedido"].isnull().sum()

    print(f"\nValores infinitos na coluna nova: {infs}")
    print(f"Valores nulos na coluna nova: {nans_finais}")
    print(f"\nEstatísticas de cashback_por_pedido:")
    print(df_novo["cashback_por_pedido"].describe())

    return df_novo


def visualizar_cashback_por_pedido(df):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        df["cashback_por_pedido"],
        bins=30,
        edgecolor="black",
        alpha=0.75,
    )

    ax.set_title("Distribuição de cashback_por_pedido", fontsize=15)
    ax.set_xlabel("Cashback por pedido")
    ax.set_ylabel("Frequência")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()