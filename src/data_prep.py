import pandas as pd
import matplotlib.pyplot as plt


def remover_duplicados(df):
    duplicados_antes = df.duplicated().sum()
    print(f"Duplicados encontrados: {duplicados_antes}")

    df_limpo = df.drop_duplicates().reset_index(drop=True)

    print(f"Linhas antes:  {df.shape[0]}")
    print(f"Linhas depois: {df_limpo.shape[0]}")

    return df_limpo
