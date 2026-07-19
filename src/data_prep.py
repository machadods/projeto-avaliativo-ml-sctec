import pandas as pd
import matplotlib.pyplot as plt


def remover_duplicados(df):
    duplicados_antes = df.duplicated().sum()
    print(f"Duplicados encontrados: {duplicados_antes}")

    df_limpo = df.drop_duplicates().reset_index(drop=True)

    print(f"Linhas antes:  {df.shape[0]}")
    print(f"Linhas depois: {df_limpo.shape[0]}")

    return df_limpo


def tratar_nulos(df, colunas):
    """
    Imputa nulos usando a MEDIANA. Escolhida porque a Fase 1 mostrou
    que essas colunas têm cauda longa (outliers puxando a média para cima),
    então a mediana representa melhor o cliente "típico".
    """
    df_tratado = df.copy()

    print("Imputação por MEDIANA:\n")

    for coluna in colunas:
        nulos_antes = df_tratado[coluna].isnull().sum()
        mediana = df_tratado[coluna].median()

        df_tratado[coluna] = df_tratado[coluna].fillna(mediana)

        print(f"- {coluna}: {nulos_antes} nulos preenchidos com a mediana ({mediana:.2f})")

    nulos_restantes = df_tratado[colunas].isnull().sum().sum()
    print(f"\nTotal de nulos restantes nessas colunas: {nulos_restantes}")

    return df_tratado


def consolidar_categorias(df):
    """
    Unifica categorias que representam o mesmo conceito mas estão
    escritas de forma diferente (achado da Fase 1).
    """
    df_tratado = df.copy()

    mapa_pagamento = {
        "CC": "Credit Card",
        "COD": "Cash on Delivery",
    }

    mapa_categoria_pedido = {
        "Mobile": "Mobile Phone",
    }

    print("ANTES - PreferredPaymentMode:")
    print(df_tratado["PreferredPaymentMode"].value_counts())
    print("\nANTES - PreferedOrderCat:")
    print(df_tratado["PreferedOrderCat"].value_counts())

    df_tratado["PreferredPaymentMode"] = df_tratado["PreferredPaymentMode"].replace(mapa_pagamento)
    df_tratado["PreferedOrderCat"] = df_tratado["PreferedOrderCat"].replace(mapa_categoria_pedido)

    print("\nDEPOIS - PreferredPaymentMode:")
    print(df_tratado["PreferredPaymentMode"].value_counts())
    print("\nDEPOIS - PreferedOrderCat:")
    print(df_tratado["PreferedOrderCat"].value_counts())

    return df_tratado


def visualizar_outliers(df, colunas):
    """
    Boxplot para confirmar visualmente os outliers já sugeridos
    pelo .describe() na Fase 1.
    """
    fig, axes = plt.subplots(1, len(colunas), figsize=(6 * len(colunas), 6))

    if len(colunas) == 1:
        axes = [axes]

    for ax, coluna in zip(axes, colunas):
        ax.boxplot(df[coluna].dropna(), vert=True)
        ax.set_title(coluna, fontsize=13)
        ax.set_ylabel("Valor")
        ax.grid(alpha=0.3)

    plt.suptitle("Boxplots - Identificação de Outliers", fontsize=15)
    plt.tight_layout()
    plt.show()


def tratar_outliers_clipping(df, colunas, limite_inferior_pct=0.01, limite_superior_pct=0.99):
    """
    Aplica CLIPPING (limita valores extremos aos percentis 1% e 99%),
    em vez de remover a linha inteira. Preserva o cliente como registro
    válido, mas reduz a distorção causada no cálculo de distâncias do KNN.
    A Árvore de Decisão não precisa desse tratamento (é robusta a outliers).
    """
    df_tratado = df.copy()

    print("Tratamento de outliers por CLIPPING (percentis 1% e 99%):\n")

    for coluna in colunas:
        limite_inf = df_tratado[coluna].quantile(limite_inferior_pct)
        limite_sup = df_tratado[coluna].quantile(limite_superior_pct)

        min_antes = df_tratado[coluna].min()
        max_antes = df_tratado[coluna].max()

        df_tratado[coluna] = df_tratado[coluna].clip(lower=limite_inf, upper=limite_sup)

        print(
            f"- {coluna}: min {min_antes:.2f} -> {df_tratado[coluna].min():.2f} | "
            f"max {max_antes:.2f} -> {df_tratado[coluna].max():.2f} "
            f"(limites: [{limite_inf:.2f}, {limite_sup:.2f}])"
        )

    return df_tratado


def validar_limpeza(df, colunas_nulos):
    print("Checklist final de validação da Fase 2:\n")

    duplicados = df.duplicated().sum()
    print(f"- Duplicados: {duplicados}  {'OK' if duplicados == 0 else 'PENDENTE'}")

    nulos = df[colunas_nulos].isnull().sum().sum()
    print(f"- Nulos nas colunas tratadas: {nulos}  {'OK' if nulos == 0 else 'PENDENTE'}")

    print(f"- Dimensão final da base: {df.shape}")