import pandas as pd
import matplotlib.pyplot as plt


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

def analisar_churn(df):

    resumo = (
        df["Churn"]
        .value_counts()
        .sort_index()
        .to_frame(name="Quantidade")
    )

    resumo["Classe"] = ["Não", "Sim"]
    
    resumo["percentual (%)"] = (
        resumo["Quantidade"] / resumo["Quantidade"].sum() * 100
    ).round(2)

    resumo = resumo.reset_index()
    resumo = resumo.rename(columns={"index": "Churn"})

    resumo = resumo[
        [
            "Churn",
            "Classe",
            "Quantidade",
            "percentual (%)"
        ]
    ]
    
    print("Distribuição da variável Churn:")
    display(resumo)
    
    plt.figure(figsize=(6,4))

    resumo.plot(
        kind="bar",
        x="Classe",
        y="Quantidade",
        legend=False
    )

    plt.title("Distribuição da variável Churn")
    plt.xlabel("Churn")
    plt.ylabel("Quantidade")
    plt.xticks(rotation=0)

    plt.tight_layout()
    plt.show()