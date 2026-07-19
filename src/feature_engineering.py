import numpy as np
import matplotlib.pyplot as plt


def checar_risco_divisao_zero(df, coluna_divisor):
    """
    Antes de qualquer divisão, verifica se existe valor 0 no divisor.
    Dividir por 0 não gera erro em pandas, gera 'inf' silenciosamente —
    e isso contaminaria o modelo sem avisar.
    """
    zeros = (df[coluna_divisor] == 0).sum()
    print(f"Valores igual a 0 em '{coluna_divisor}': {zeros}")
    return zeros
