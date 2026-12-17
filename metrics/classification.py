import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics  import f1_score
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt


def compute_TP(y_act: NDArray[int], y_pred: NDArray[int]) -> int:
    TP = 0
    for i in range(len(y_pred)):
        if y_pred[i] > 0 and y_pred[i] == y_act[i]:
            TP += 1
    return TP


def compute_FN(y_act: NDArray[int], y_pred: NDArray[int]) -> int:
    FN = 0
    for i in range(len(y_pred)):
        if y_pred[i] == 0 and y_pred[i] != y_act[i]:
            FN += 1
    return FN


def compute_FP(y_act: NDArray[int], y_pred: NDArray[int]) -> int:
    FP = 0
    for i in range(len(y_pred)):
        if y_pred[i] == 1 and y_pred[i] != y_act[i]:
            FP += 1
    return FP


def compute_TN(y_act: NDArray[int], y_pred: NDArray[int]) -> int:
    TN = 0
    for i in range(len(y_pred)):
        if y_pred[i] == 0 and y_pred[i] == y_act[i]:
            TN += 1
    return TN


def accuracy(y_act: NDArray[int], y_pred: NDArray[int]) -> int:
    counter= 0
    for i in range(len(y_act)):
        if y_act[i] == y_pred[i]:
            counter += 1
    final = counter / len(y_act)
    return final


def precision(y_act: NDArray[int], y_pred: NDArray[int]) -> int:
    TP = compute_TP(y_act, y_pred)
    FP = compute_FP(y_act, y_pred)
    final = TP / (TP + FP)
    return final


def recall(y_act: NDArray[int], y_pred: NDArray[int],) -> int:
    TP = compute_TP(y_act, y_pred)
    FN = compute_FN(y_act, y_pred)
    final = TP / (TP + FN)
    return final


def compute_confusion_matrix(y_act: NDArray[int], y_pred: NDArray[int]):
    TP = compute_TP(y_act, y_pred)
    FN = compute_FN(y_act, y_pred)
    FP = compute_FP(y_act, y_pred)
    TN = compute_TN(y_act, y_pred)

    data = [[TN, FP],
            [FN, TP]]

    the_bigger = 0
    the_smallest = 0
    plt.figure(0)
    plt.title('Confusion Matrix (custom)')

    for i in range(len(data)):
        for j in range(len(data)):
            if data[i][j] > the_bigger:
                the_bigger = data[i][j]
            if data[i][j] < the_smallest:
                the_smallest = data[i][j]

    table = plt.table(data, loc = "center", cellLoc="center")
    for i in range(len(data)):
        for j in range(len(data)):
            heat_val = (data[i][j] - the_smallest) / (the_bigger - the_smallest)
            table[(i, j)].set_facecolor(plt.cm.Blues(heat_val))

    plt.box(on=None)
    table.scale(1,12)
    plt.xticks([])
    plt.yticks([])
    plt.xlabel("Predicted label", labelpad=20)
    plt.ylabel("True label", labelpad=15)


def compute_f1_score(y_act: NDArray[int], y_pred: NDArray[int],) -> int:
    precision_val = precision(y_act, y_pred)
    recall_val = recall(y_act, y_pred)
    f1 = 2 * ((precision_val * recall_val) /( precision_val + recall_val))
    return f1


def compute_roc_curve(y_act: NDArray[int], y_score: NDArray[float]) -> tuple[float]:
    unique_scores = np.sort(np.unique(y_score))[::-1]
    thresholds = np.r_[unique_scores[0] + 1e-12, unique_scores]
    TPR_values = []
    FPR_values = []
    for threshold in thresholds:
        y_pred = []
        for elem in y_score:
            if elem >= threshold:
                y_pred.append(1)
            else:
                y_pred.append(0)
        TPR = recall(y_act, y_pred)
        FPR = compute_FP(y_act, y_pred)/ (compute_TN(y_act, y_pred) + compute_FP(y_act, y_pred))

        TPR_values.append(TPR)
        FPR_values.append(FPR)

    return thresholds, TPR_values, FPR_values



if __name__ == '__main__':
    Y_act = np.array([1, 0, 1, 1, 0, 1, 0])
    Y_pred = np.array([0, 1, 1, 0, 1, 1, 1])
    Y_score = np.array([0.1, 0.3, 0.4, 0.9, 0.1, 0.2, 0.6])

    print("ACCURACY: ")
    print(accuracy(Y_act, Y_pred))
    print(accuracy_score(Y_act, Y_pred))
    print("--"*10)

    print("PRECISION: ")
    print(precision(Y_act, Y_pred))
    print(precision_score(Y_act, Y_pred))
    print("--" * 10)

    print("RECALL: ")
    print(recall(Y_act, Y_pred))
    print(recall_score(Y_act, Y_pred))
    print("--" * 10)

    compute_confusion_matrix(Y_act, Y_pred)
    CM = confusion_matrix(Y_act, Y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=CM)
    plt.figure(1)
    plt.title("Confusion Matrix (scikit-learn)")
    disp.plot(cmap=plt.cm.Blues, ax=plt.gca())

    print("F1 SCORE: ")
    print(compute_f1_score(Y_act, Y_pred))
    print(f1_score(Y_act, Y_pred))
    print("--" * 10)

    plt.figure(2)
    plt.title("ROC Curve (scikit-learn)")
    TPR, FPR, _ = roc_curve(Y_act, Y_score)
    plt.plot(FPR, TPR)

    plt.figure(3)
    plt.title("ROC Curve (custom)")
    thresholds, TPR, FPR = compute_roc_curve(Y_act, Y_score)
    plt.plot(FPR, TPR)


    plt.show()