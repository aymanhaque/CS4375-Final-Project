from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# --------------------------------------------------
# 1. Evaluate classification performance
# --------------------------------------------------

def evaluate_model(y_true, y_pred, y_scores):

    # Extract confusion matrix counts
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Calculate evaluation metrics
    results = {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "ROC-AUC": roc_auc_score(y_true, y_scores),

        "Average Precision": average_precision_score(
            y_true, y_scores
        ),

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

    return results