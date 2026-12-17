import logging

import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score


def compute_mae(y_act: np.ndarray[float], y_pred: np.ndarray[float]) -> float:
    sum = 0
    for i in range(len(y_act)):
        if y_pred[i] == None or np.isnan(y_pred[i]):
            logging.warning("y_pred contains None or np.nan")
            continue
        sum += abs(y_act[i] - y_pred[i])

    mean = sum / len(y_act)
    return mean


def compute_mse(y_act: np.ndarray[float], y_pred: np.ndarray[float]) -> float:
    sum = 0
    for i in range(len(y_act)):
        if y_pred[i] == None or np.isnan(y_pred[i]):
            logging.warning("y_pred contains None or np.nan")
            continue
        sum += (y_act[i] - y_pred[i]) ** 2

    mean = sum / len(y_act)
    return mean


def compute_rmse(y_act: np.ndarray[float], y_pred: np.ndarray[float]) -> float:
    final = compute_mse(y_act, y_pred) ** (1/2)
    return final


def compute_r2(y_act: np.ndarray[float], y_pred: np.ndarray[float]) -> float:
    denominator = 0
    numerator = 0
    mean = np.mean(y_act)

    for i in range(len(y_act)):
        numerator += (y_act[i] - y_pred[i]) ** 2
    for i in range(len(y_act)):
        denominator += (y_act[i] - mean) ** 2
    final =  numerator / denominator
    return 1 - final


if __name__ == '__main__':
    y_act = np.array([1.4, 3.5, 8.9, 7.7])
    y_pred = np.array([1.6, 3.0, 5.5, 7.5])

    print("MEAN ABSOLUTE ERROR: ")
    print(compute_mae(y_act, y_pred))
    print(mean_absolute_error(y_act, y_pred))
    print("--" * 10)

    print("MEAN SQUARED ERROR: ")
    print(compute_mse(y_act, y_pred))
    print(mean_squared_error(y_act, y_pred))
    print("--" * 10)

    print("ROOT SQUARED ERROR: ")
    print(compute_rmse(y_act, y_pred))
    print(root_mean_squared_error(y_act, y_pred))
    print("--" * 10)

    print("R2: ")
    print(compute_r2(y_act, y_pred))
    print(r2_score(y_act, y_pred))
    print("--" * 10)