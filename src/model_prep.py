import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def preparar_encoding(df):
    """
    Remove CustomerID (não é preditor, é apenas identificador) e aplica
    One-Hot Encoding nas colunas categóricas nominais. Retorna X (preditoras)
    e y (alvo) já separados.
    """
    df_modelo = df.drop(columns=["CustomerID"])

    colunas_categoricas = [
        "PreferredLoginDevice",
        "PreferredPaymentMode",
        "Gender",
        "PreferedOrderCat",
        "MaritalStatus",
    ]

    print(f"Colunas antes do encoding: {df_modelo.shape[1]}")

    df_encoded = pd.get_dummies(df_modelo, columns=colunas_categoricas, drop_first=True)

    print(f"Colunas depois do encoding: {df_encoded.shape[1]}")

    y = df_encoded["Churn"]
    X = df_encoded.drop(columns=["Churn"])

    return X, y


def dividir_treino_teste(X, y, test_size=0.20, random_state=42):
    """
    Split estratificado: mantém a mesma proporção de Churn (83%/17%)
    tanto no treino quanto no teste.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    print("Proporção de Churn no treino:")
    print(y_train.value_counts(normalize=True).round(4) * 100)

    print("\nProporção de Churn no teste:")
    print(y_test.value_counts(normalize=True).round(4) * 100)

    return X_train, X_test, y_train, y_test


def balancear_treino(X_train, y_train, random_state=42):
    """
    Aplica SMOTE (Synthetic Minority Oversampling) SOMENTE no treino.
    Regra de ouro: nunca balancear o teste, senão o teste deixa de
    representar a realidade e passamos a "vazar" informação sintética
    para a avaliação do modelo.
    """
    print("Distribuição ANTES do SMOTE (treino):")
    print(y_train.value_counts())

    smote = SMOTE(random_state=random_state)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    print("\nDistribuição DEPOIS do SMOTE (treino):")
    print(y_train_bal.value_counts())

    return X_train_bal, y_train_bal


def escalonar_para_knn(X_train_bal, X_test, colunas_continuas):
    """
    StandardScaler EXCLUSIVO para o KNN. fit_transform no treino já
    balanceado, transform (sem re-ajustar) no teste — assim o teste
    nunca influencia o cálculo de média/desvio-padrão do scaler,
    evitando vazamento de dados.

    As colunas de One-Hot Encoding (0/1) e o alvo não entram aqui.
    A Árvore de Decisão vai usar X_train_bal / X_test originais,
    sem nenhuma dessas transformações.
    """
    scaler = StandardScaler()

    X_train_knn = X_train_bal.copy()
    X_test_knn = X_test.copy()

    X_train_knn[colunas_continuas] = scaler.fit_transform(X_train_bal[colunas_continuas])
    X_test_knn[colunas_continuas] = scaler.transform(X_test[colunas_continuas])

    print("Exemplo de escala ANTES (treino balanceado):")
    print(X_train_bal[colunas_continuas].describe().loc[["mean", "std"]].round(2))

    print("\nExemplo de escala DEPOIS (treino balanceado):")
    print(X_train_knn[colunas_continuas].describe().loc[["mean", "std"]].round(2))

    return X_train_knn, X_test_knn