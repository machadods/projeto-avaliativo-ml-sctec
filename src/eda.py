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


def analisar_valores_ausentes(df):
    nulos = df.isnull().sum()
    nulos = nulos[nulos > 0].sort_values(ascending=False)

    print("Valores ausentes por coluna:")
    display(nulos.to_frame(name="Valores ausentes"))

def analisar_duplicados(df):
    duplicados = df.duplicated().sum()

    print(f"Registros duplicados: {duplicados}")

def analisar_tipos(df):
    print(df.dtypes.to_frame(name="Tipo"))
