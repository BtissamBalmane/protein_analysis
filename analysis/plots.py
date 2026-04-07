import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import precision_recall_curve, auc
from sklearn.metrics import confusion_matrix
import numpy as np


def plot_roc_curve(y_true, y_scores, save_path="results/roc_curve.png"):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Active Site Prediction")
    plt.legend()

    import os
    os.makedirs("results", exist_ok=True)
    plt.savefig(save_path)

    print(f"📈 ROC curve saved to {save_path}")


def plot_pr_curve(y_true, y_scores, save_path="results/pr_curve.png"):
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        pr_auc = auc(recall, precision)

        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(recall, precision, label=f"PR AUC = {pr_auc:.3f}")

        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve - Active Site Prediction")
        plt.legend()

        import os
        os.makedirs("results", exist_ok=True)
        plt.savefig(save_path)

        print(f"📈 PR curve saved to {save_path}")


def plot_confusion_matrix(y_true, y_scores, save_path="results/confusion_matrix.png"):
    import matplotlib.pyplot as plt

    y_pred = (np.array(y_scores) > 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    plt.figure()
    plt.imshow(cm)

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.colorbar()

    import os
    os.makedirs("results", exist_ok=True)
    plt.savefig(save_path)

    print(f"📊 Confusion matrix saved to {save_path}")