import numpy as np
import logging
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score
import math


y_act = np.array([1.4, 3.5, 8.9, 7.7])
y_pred = np.array([1.6, 3.0, 5.5, 7.5])

def mae(y_act: np.ndarray[float], y_pred: np.ndarray[float]) -> float:
    sum = 0
    for i in range(len(y_act)):
        if y_pred[i] == None or np.isnan(y_pred[i]):
            logging.warning(" y_pred wystepuje None lub np.nan")
            continue
        sum += abs(y_act[i] - y_pred[i])

    mean = sum / len(y_act)
    return mean

print(mae(y_act, y_pred))

print(mean_absolute_error(y_act, y_pred))

def mse(y_act: np.ndarray[float], y_pred: np.ndarray[float]) -> float:
    sum = 0
    for i in range(len(y_act)):
        if y_pred[i] == None or np.isnan(y_pred[i]):
            logging.warning(" y_pred wystepuje None lub np.nan")
            continue
        sum += (y_act[i] - y_pred[i]) ** 2

    mean = sum / len(y_act)
    return mean

print(mse(y_act, y_pred))
print(mean_squared_error(y_act, y_pred))

def rmse(y_act: np.ndarray[float], y_pred: np.ndarray[float]) -> float:
    final = mse(y_act, y_pred) ** (1/2)
    return final

print(rmse(y_act, y_pred))
print(root_mean_squared_error(y_act, y_pred))

def r2(y_act: np.ndarray[float], y_pred: np.ndarray[float]) -> float:
    denominator = 0
    numerator = 0
    mean = np.mean(y_act)

    for i in range(len(y_act)):
        numerator += (y_act[i] - y_pred[i]) ** 2
    for i in range(len(y_act)):
        denominator += (y_act[i] - mean) ** 2
    final =  numerator / denominator
    return 1 - final

print(r2(y_act, y_pred))
print(r2_score(y_act, y_pred))