def get_confusion_matrix(y_true, y_pred):
    TP = FP = FN = TN = 0
    for true, pred in zip(y_true, y_pred):
        t = true.index(1)
        p = pred.index(max(pred))
        if t == 1 and p == 1:
            TP += 1
        elif t == 1 and p == 0:
            FN += 1
        elif t == 0 and p == 1:
            FP += 1
        elif t == 0 and p == 0:
            TN += 1
    return TP, TN, FP, FN

def print_confusion_matrix(TP, TN, FP, FN):
    print(f"\nConfusion Matrix:")
    print(f"               Predicted 0    Predicted 1")
    print(f"Actual 0       {TN:14}    {FP:13}")
    print(f"Actual 1       {FN:14}    {TP:13}")
    acc = (TP + TN) / (TP + TN + FP + FN)
    print(f"\nAccuracy: {acc:.2f}")
