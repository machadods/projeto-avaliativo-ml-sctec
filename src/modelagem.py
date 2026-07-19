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
