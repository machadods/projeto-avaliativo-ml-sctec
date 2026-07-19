import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

def testar_knn(X_train, y_train, X_test, y_test, valores_k):
    """
    Treina um KNN para cada valor de K e mede acurácia/F1 em treino e teste.
    Usa F1 (não só acurácia) porque a base é desbalanceada por natureza —
    mesmo balanceando o treino, o teste continua com a proporção real (83/17),
    então acurácia sozinha pode mascarar um modelo ruim pra classe minoritária.
    """
    resultados = []

    for k in valores_k:
        modelo= KNeighborsClassifier(n_neighbors=k)
        modelo.fit(X_train, y_train)

        pred_train = modelo.predict(X_train)
        pred_test = modelo.predict(X_test)

        resultados.append({
            "K": k,
            "acc_treino": accuracy_score(y_train, pred_train),
            "acc_teste": accuracy_score(y_test, pred_test),
            "f1_treino": f1_score(y_train, pred_train),
            "f1_teste": f1_score(y_test, pred_test),
        })
    df_resultados= pd.DataFrame(resultados)
    print(df_resultados.round(4))
    return df_resultados

def testar_arvore(X_train, y_train, X_test, y_test, valores_depth):
    """
    Mesma lógica do KNN, mas variando max_depth da Árvore de Decisão.
    None = sem limite de profundidade (caso clássico de overfitting extremo).
    """
    resultados = []

    for depth in valores_depth:
        modelo = DecisionTreeClassifier(max_depth=depth, random_state=42)
        modelo.fit(X_train, y_train)

        pred_train = modelo.predict(X_train)
        pred_test = modelo.predict(X_test)

        resultados.append({
            "max_depth": depth if  depth is not None else "None",
            "acc_treino": accuracy_score(y_train, pred_train),
            "acc_teste": accuracy_score(y_test, pred_test),
            "f1_treino": f1_score(y_train, pred_train),
            "f1_teste": f1_score(y_test, pred_test),
        })

    df_resultados =  pd.DataFrame(resultados)
    print(df_resultados.round(4))
    return df_resultados


def plotar_overfitting(df_resultados, eixo_x, titulo):
    """
    Plota treino x teste lado a lado. Quando a linha de treino sobe
    e a de teste estagna ou cai, é o sinal visual clássico de overfitting.
    """

    fig, axes = plt.subplots(1,2, figsize=(14, 5))

    axes[0].plot(df_resultados[eixo_x].astype(str), df_resultados["acc_treino"],marker="o", label="Treino")
    axes[0].plot(df_resultados[eixo_x].astype(str), df_resultados["acc_teste"], marker="o", label="Teste")
    axes[0].set_title(f"Acurácia - {titulo}")
    axes[0].set_xlabel(eixo_x)
    axes[0].set_ylabel("Acurácia")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(df_resultados[eixo_x].astype(str), df_resultados["f1_treino"], marker="o", label="Treino")
    axes[1].plot(df_resultados[eixo_x].astype(str), df_resultados["f1_teste"], marker="o", label="Teste")
    axes[1].set_title(f"F1-Score (classe Churn) - {titulo}")
    axes[1].set_xlabel(eixo_x)
    axes[1].set_ylabel("F1-score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)


    plt.tight_layout()
    plt.show()