import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics  import f1_score
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

y_act = np.array([1, 0, 1, 1, 0, 1, 0])
y_pred = np.array([0, 1, 1, 0, 1, 1, 1])
y_score = np.array([0.1, 0.3, 0.4, 0.9, 0.1, 0.2, 0.6])

def calc_TP(y_act: np.ndarray[int], y_pred: np.ndarray[int]) -> int:
    TP = 0
    for i in range(len(y_pred)):
        if y_pred[i] > 0 and y_pred[i] == y_act[i]:
            TP += 1
    return TP

def calc_FN(y_act: np.ndarray[int], y_pred: np.ndarray[int]) -> int:
    FN = 0
    for i in range(len(y_pred)):
        if y_pred[i] == 0 and y_pred[i] != y_act[i]:
            FN += 1
    return FN

def calc_FP(y_act: np.ndarray[int], y_pred: np.ndarray[int]) -> int:
    FP = 0
    for i in range(len(y_pred)):
        if y_pred[i] == 1 and y_pred[i] != y_act[i]:
            FP += 1
    return FP

def calc_TN(y_act: np.ndarray[int], y_pred: np.ndarray[int]) -> int:
    TN = 0
    for i in range(len(y_pred)):
        if y_pred[i] == 0 and y_pred[i] == y_act[i]:
            TN += 1
    return TN

def accuracy(y_act: np.ndarray[int], y_pred: np.ndarray[int]) -> int:
    counter= 0
    for i in range(len(y_act)):
        if y_act[i] == y_pred[i]:
            counter += 1
    final = counter / len(y_act)
    return final

print(accuracy(y_act, y_pred))
print(accuracy_score(y_act, y_pred))

def precision(y_act: np.ndarray[int], y_pred: np.ndarray[int]) -> int:
    TP = calc_TP(y_act, y_pred)
    FP = calc_FP(y_act, y_pred)
    final = TP / (TP + FP)
    return final

print(precision(y_act, y_pred))
print(precision_score(y_act, y_pred))
    
def recall(y_act: np.ndarray[int], y_pred: np.ndarray[int],) -> int:
    TP = calc_TP(y_act, y_pred)
    FN = calc_FN(y_act, y_pred)
    final = TP / (TP + FN)
    return final

print(recall(y_act, y_pred))
print(recall_score(y_act, y_pred))

def confusion_matrix_our(y_act: np.ndarray[int], y_pred: np.ndarray[int]):
    TP = calc_TP(y_act, y_pred)
    FN = calc_FN(y_act, y_pred)
    FP = calc_FP(y_act, y_pred)
    TN = calc_TN(y_act, y_pred)

    data = [[TN, FP],
            [FN, TP]]

    the_bigger = 0
    the_smallest = 0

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
    plt.show()

confusion_matrix_our(y_act, y_pred)
CM = confusion_matrix(y_act, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=CM)

disp.plot(cmap=plt.cm.Blues)
plt.show()


def f1_score_our(y_act: np.ndarray[int], y_pred: np.ndarray[int],) -> int:
    precision_val = precision(y_act, y_pred)
    recall_val = recall(y_act, y_pred)
    f1 = 2 * ((precision_val * recall_val) /( precision_val + recall_val))
    return f1
print(f1_score_our(y_act, y_pred))
print(f1_score(y_act, y_pred))

TPR, FPR, _ =  roc_curve(y_act, y_score)

plt.plot( FPR, TPR)
plt.show()

def compute_roc_curve(y_act:np.ndarray[int], y_score: np.ndarray[float]) -> tuple[float]:
    y_pred = []
    thresshold = 0.1
    for elem in y_score:
        if elem > thresshold:
            y_pred.append(1)
        else:
            y_pred.append(0)
    TPR = recall(y_act, y_pred)
    FPR = calc_FP(y_act, y_pred)/ (calc_TN(y_act, y_pred) + calc_FP(y_act, y_pred))
    return thresshold, TPR, FPR

print(compute_roc_curve(y_act, y_score))