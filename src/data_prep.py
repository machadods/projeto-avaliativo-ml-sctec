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
