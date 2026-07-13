import pandas as pd


def carregar_dados(caminho):
    df = pd.read_csv(caminho)
    return df


def mostrar_dimensao(df):
    print("Dimensões da base de dados:")
    print(df.shape)


def mostrar_informacoes(df):
    print("\nInformações da base:")
    df.info()


def mostrar_estatisticas(df):
    print("\nEstatísticas descritivas:")
    display(df.describe())