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

def analisar_variaveis_numericas(df):

    colunas = [
        "Tenure",
        "WarehouseToHome",
        "HourSpendOnApp",
        "CashbackAmount"
    ]

    for coluna in colunas:

        media = df[coluna].mean()
        mediana= df[coluna].median()

        fig, ax = plt.subplots(figsize=(10,8))

        ax.hist(
            df[coluna].dropna(),
            bins=25,
            edgecolor="black",
            alpha=0.75
        )

        ax.axvline(
            media,
            color="red",
            linestyle="--",
            linewidth=2.5,
            label=f"Média = {media:.2f}"
        )

        ax.axvline(
            mediana,
            color="green",
            linestyle="-.",
            linewidth=2.5,
            label=f"Mediana = {mediana:.2f}"
        )

        ax.set_title(f"Distribuição de {coluna}", fontsize=15)
        ax.set_xlabel(coluna)
        ax.set_ylabel("Frequência")

        ax.grid(alpha=0.3)

        ax.legend()

        plt.tight_layout()
        plt.show()

def analisar_variaveis_categoricas(df):
    colunas = [
        "PreferredLoginDevice",
        "PreferredPaymentMode",
        "Gender",
        "PreferedOrderCat",
        "MaritalStatus"
    ] 

    for coluna in colunas:

        frequencia = (
            df[coluna]
            .value_counts()
            .sort_values(ascending=False)  
        )

        percentual = (
            frequencia / frequencia.sum() * 100
        ).round(2)

        resumo = pd.DataFrame({
            "Quantidade": frequencia,
            "Percentual (%)": percentual
        })

        print(f"\nDistribuição de {coluna}")
        display("resumo")

        fig, ax = plt.subplots(figsize=(12,10))

        barras = ax.bar(
            resumo.index,
            resumo["Quantidade"],
            edgecolor="black",
            alpha=0.8
        )

        for barra, valor, perc in zip(
            barras,
            resumo["Quantidade"],
            resumo["Percentual (%)"]
        ):

            ax.text(
                barra.get_x() + barra.get_width()/2,
                barra.get_height(),
                f"{valor}\n{perc:.1}%)",
                ha="center",
                va="bottom",
                fontsize=12
            )

        ax.set_title(f"Distribuiçao de {coluna}", fontsize=20)
        ax.set_xlabel(coluna)
        ax.set_ylabel("Quantidade")

        plt.xticks(rotation=20) 
        plt.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.show()