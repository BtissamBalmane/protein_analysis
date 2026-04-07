"""
GNN training logic (CLEAN + RESEARCH READY)
"""
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from models.gnn import ActiveSiteGNN
from config.settings import get_config
from utils.logger import logger


class GNNTrainer:
    """Train GNN model"""

    def __init__(self):
        self.config = get_config()
        self.epochs = self.config.model['epochs']
        self.learning_rate = self.config.model['learning_rate']
        self.weight_decay = self.config.model['weight_decay']
        self.model_save_path = self.config.model['model_save_path']

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.optimizer = None

    def initialize_model(self):
        """Initialize model and optimizer"""
        self.model = ActiveSiteGNN().to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

    def train(self, train_loader, val_loader, class_weights):
        """Train model + save best + evaluate once at end"""

        if self.model is None:
            self.initialize_model()

        weight = class_weights.to(self.device)

        best_val_loss = float('inf')
        patience = 8
        counter = 0

        # ================= TRAINING LOOP =================
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0

            for data in train_loader:
                data = data.to(self.device)

                self.optimizer.zero_grad()
                out = self.model(data)

                loss = F.cross_entropy(out, data.y, weight=weight)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)

                self.optimizer.step()
                total_loss += loss.item()

            train_loss = total_loss / len(train_loader)

            # ---------------- VALIDATION ----------------
            self.model.eval()
            val_loss = 0

            with torch.no_grad():
                for data in val_loader:
                    data = data.to(self.device)
                    out = self.model(data)
                    loss = F.cross_entropy(out, data.y, weight=weight)
                    val_loss += loss.item()

            val_loss /= len(val_loader)

            print(f"Epoch {epoch + 1}: Train={train_loss:.4f}, Val={val_loss:.4f}")

            # -------- Early stopping --------
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                counter = 0
                torch.save(self.model.state_dict(), self.model_save_path)
            else:
                counter += 1

            if counter >= patience:
                print("⛔ Early stopping triggered")
                break

        # ================= FINAL EVALUATION =================
        print("📊 Evaluating model on validation set...")

        self.model.eval()
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for data in val_loader:
                data = data.to(self.device)
                out = self.model(data)
                probs = F.softmax(out, dim=1)[:, 1]

                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(data.y.cpu().numpy())

        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)

        pred_labels = (all_probs > 0.5).astype(int)

        # ✅ Metrics
        metrics = {
            "accuracy": float(accuracy_score(all_labels, pred_labels)),
            "precision": float(precision_score(all_labels, pred_labels, zero_division=0)),
            "recall": float(recall_score(all_labels, pred_labels, zero_division=0)),
            "f1_score": float(f1_score(all_labels, pred_labels, zero_division=0)),
            "roc_auc": float(roc_auc_score(all_labels, all_probs)) if len(set(all_labels)) > 1 else 0.0
        }

        print("📊 Metrics:", metrics)

        # ================= SAVE METRICS =================
        os.makedirs("models", exist_ok=True)

        with open("models/gnn_metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)

        print("💾 Metrics saved to models/gnn_metrics.json")

        return metrics

    def save_model(self):
        """Save trained model"""
        torch.save(self.model.state_dict(), self.model_save_path)
        logger.success(f"GNN model saved as '{self.model_save_path}'")

    def get_model(self):
        """Get trained model"""
        return self.model

    def test(self, test_loader):
        """Test model (optional for later)"""
        self.model.eval()
        y_true = []
        y_score = []

        with torch.no_grad():
            for data in test_loader:
                data = data.to(self.device)
                out = self.model(data)
                pred = F.softmax(out, dim=1)[:, 1]

                y_true.extend(data.y.cpu().numpy())
                y_score.extend(pred.cpu().numpy())

        return y_true, y_score


gnn_trainer = GNNTrainer()
