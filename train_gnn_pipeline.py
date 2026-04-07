import warnings

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from analysis.plots import plot_roc_curve, plot_pr_curve, plot_confusion_matrix
from graph import graph_data_loader
from models import gnn_trainer

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore")

import os
import json

# Safe loading for PyTorch 2.6+
try:
    from torch.serialization import add_safe_globals
    from torch_geometric.data import Data
    add_safe_globals([Data])
except ImportError:
    pass

from utils.logger import logger


def train_gnn_pipeline():
    """Complete GNN training pipeline."""
    logger.blue("🚀 Training GNN on labeled graphs...")

    dataset, class_weights, stats = graph_data_loader.load_labeled_graphs()
    if dataset is None:
        return None

    train_set, val_set, test_set = graph_data_loader.split_dataset(dataset)
    train_loader, val_loader, test_loader = graph_data_loader.create_loaders(
        train_set, val_set, test_set
    )

    gnn_trainer.train(train_loader, val_loader, class_weights)
    gnn_trainer.save_model()

    # ================= TEST EVALUATION =================
    test_true, test_scores = gnn_trainer.test(test_loader)

    test_true = np.array(test_true)
    test_scores = np.array(test_scores)
    os.makedirs("results", exist_ok=True)

    plot_roc_curve(test_true, test_scores)
    plot_pr_curve(test_true, test_scores)

    threshold = 0.9
    test_pred = (test_scores > threshold).astype(int)
    plot_confusion_matrix(test_true, test_pred)

    test_metrics = {
        "accuracy": float(accuracy_score(test_true, test_pred)),
        "precision": float(precision_score(test_true, test_pred, zero_division=0)),
        "recall": float(recall_score(test_true, test_pred, zero_division=0)),
        "f1_score": float(f1_score(test_true, test_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_true, test_scores)) if len(set(test_true)) > 1 else 0.0
    }

    print("\n🧪 TEST METRICS:", test_metrics)

    # ✅ SAVE METRICS TO FILE
    os.makedirs("models", exist_ok=True)


    with open("models/gnn_test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=4)

    print("💾 Test metrics saved to models/gnn_test_metrics.json")
    try:
        with open("models/gnn_metrics.json", "r") as f:
            val_metrics = json.load(f)
    except Exception:
        val_metrics = {}

    return {
        "validation": val_metrics,
        "active_site": test_metrics
    }
