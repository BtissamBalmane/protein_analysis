"""
Model evaluation and metrics
"""
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, matthews_corrcoef, roc_auc_score, average_precision_score
from colorama import Fore
from utils.logger import logger


class GNNEvaluator:
    """Evaluate GNN model performance"""
    
    def __init__(self, model, device):
        self.model = model
        self.device = device
    
    def evaluate(self, test_loader):
        """Evaluate model on test set"""
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for data in test_loader:
                data = data.to(self.device)
                out = self.model(data)
                prob = torch.softmax(out, dim=1)[:, 1] 
                pred = out.argmax(dim=1)
                all_probs.extend(prob.cpu().numpy())
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(data.y.cpu().numpy())
        
        # Calculate metrics
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        prec = precision_score(all_labels, all_preds, zero_division=0)
        rec = recall_score(all_labels, all_preds, zero_division=0)
        mcc = matthews_corrcoef(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.0
        auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
        pr_auc = average_precision_score(all_labels, all_probs) \
         if len(set(all_labels)) > 1 else 0.0


        
        # Print results
        logger.success(f"✅ GNN Performance on Test Set:")
        logger.success( f"   AUC: {auc:.4f} | PR-AUC: {pr_auc:.4f} |  F1: {f1:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | MCC: {mcc:.4f}")


        
        # Return metrics dictionary
        return {
            "active_site": {
                "F1": round(f1, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "MCC": round(mcc, 4),
                "AUC": round(auc, 4),
                "PR_AUC": round(pr_auc, 4)

            }
        }


def create_evaluator(model, device):
    """Factory function to create evaluator"""
    return GNNEvaluator(model, device)