import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


def treinar_modelos_finais(X_train_knn, X_test_knn, X_train_bal, X_test, y_train_bal, y_test):
    """
    Treina as duas configurações finais escolhidas na Fase 5:
    KNN com K=3 (dados escalonados) e Árvore com max_depth=7 (dados sem escalonamento).
    """
    knn_final = KNeighborsClassifier(n_neighbors=3)
    knn_final.fit(X_train_knn, y_train_bal)
    pred_knn = knn_final.predict(X_test_knn)

    arvore_final = DecisionTreeClassifier(max_depth=7, random_state=42)
    arvore_final.fit(X_train_bal, y_train_bal)
    pred_arvore = arvore_final.predict(X_test)

    return knn_final, pred_knn, arvore_final, pred_arvore


def relatorio_classificacao(y_test, pred, nome_modelo):
    print(f"Classification Report - {nome_modelo}\n")
    print(classification_report(y_test, pred, target_names=["Não Churn", "Churn"]))
