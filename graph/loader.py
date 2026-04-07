
"""
Load and manage graph datasets
"""
import os
import torch
import random
from torch_geometric.data import DataLoader
from config.settings import get_config
from utils.logger import logger
from colorama import Fore


class GraphDataLoader:
    """Load and split graph datasets"""
    
    def __init__(self):
        self.config = get_config()
        self.labeled_folder = self.config.folders['graph_labeled_folder']
        self.batch_size = self.config.model['batch_size']
    
    def load_labeled_graphs(self):
        """Load all labeled graphs"""
        graph_files = [
            f for f in os.listdir(self.labeled_folder)
            if f.endswith("_graph_labeled.pt")
        ]
        
        if not graph_files:
            logger.error("No labeled graphs found for training.")
            return None, None, None
        
        dataset = []
        total_active = 0
        total_nodes = 0
        
        for f in graph_files:
            path = os.path.join(self.labeled_folder, f)
            try:
                data = torch.load(path, weights_only=False)
                if hasattr(data, 'y') and data.y is not None:

                    active_count = data.y.sum().item()

                    # ================= BALANCE NODES =================
                    y = data.y

                    pos_idx = (y == 1).nonzero(as_tuple=True)[0]
                    neg_idx = (y == 0).nonzero(as_tuple=True)[0]

                    if len(pos_idx) == 0:
                        continue

                    # 🔥 keep ALL positives + limited negatives
                    max_neg = min(len(neg_idx), len(pos_idx) * 5)  # 1:5 ratio

                    neg_sampled = neg_idx[torch.randperm(len(neg_idx))[:max_neg]]

                    keep_idx = torch.cat([pos_idx, neg_sampled])
                    keep_idx = keep_idx[torch.randperm(len(keep_idx))]
                    # ================= APPLY NODE FILTER =================
                    data.x = data.x[keep_idx]
                    data.y = data.y[keep_idx]
                    data.pos = data.pos[keep_idx]

                    # ================= REBUILD EDGE INDEX =================
                    old_to_new = -torch.ones(y.size(0), dtype=torch.long)
                    old_to_new[keep_idx] = torch.arange(len(keep_idx))

                    row, col = data.edge_index

                    mask_edges = (old_to_new[row] >= 0) & (old_to_new[col] >= 0)

                    new_row = old_to_new[row[mask_edges]]
                    new_col = old_to_new[col[mask_edges]]

                    data.edge_index = torch.stack([new_row, new_col], dim=0)

                    dataset.append(data)

                    total_active += data.y.sum().item()
                    total_nodes += data.y.size(0)
            except Exception as e:
                logger.warning(f"Skipping {f}: {e}")
        
        if total_active == 0:
            logger.error("No active sites in dataset!")
            return None, None, None
        
        # Compute class weights
        neg = total_nodes - total_active
        pos = total_active
        weight = torch.tensor([1.0, neg / pos], dtype=torch.float) if pos > 0 else torch.ones(2)
        weight[1] = min(weight[1], 50.0)
        logger.info(f"Class weights: non-active=1.0, active={weight[1]:.2f}")

        print(f"✅ Clean graphs loaded: {len(dataset)}")
        print(f"🎯 Total active residues: {total_active}")
        print(f"📊 Total nodes: {total_nodes}")

        # ✅ SAVE CLEAN DATASET HERE
        torch.save(dataset, "data/clean_dataset.pt")
        print("💾 Clean dataset saved to data/clean_dataset.pt")
        return dataset, weight, (total_active, total_nodes)
    
    def split_dataset(self, dataset):
        """Split dataset into train and test sets"""
        # Ensure test set has active sites
        random.shuffle(dataset)

        test_set = []
        remaining = []

        # 20% test set, must contain active sites
        test_target = max(1, len(dataset) // 5)

        
        for data in dataset:
            if data.y.sum() > 0 and len(test_set)  < test_target:
                test_set.append(data)
            else:
                remaining.append(data)
        
        if not test_set:
            test_set = [dataset[0]]
            remaining = dataset[1:]
        # ---- Validation split from remaining data ----
        val_target = max(1, len(remaining) // 6)  # ~15%
        val_set = remaining[:val_target]
        train_set = remaining[val_target:]


        return train_set, val_set, test_set
    
    def create_loaders(self, train_set, val_set, test_set):
        """Create DataLoaders for train and test sets"""
        train_loader = DataLoader(
            train_set,
            batch_size=min(self.batch_size, len(train_set)),
            shuffle=True
        )
        val_loader = DataLoader(
            val_set,
            batch_size=min(self.batch_size, len(val_set)),
            shuffle=False
        )

        test_loader = DataLoader(
            test_set,
            batch_size=min(self.batch_size, len(test_set)),
            shuffle=False
        )
        return train_loader, val_loader, test_loader

graph_data_loader = GraphDataLoader()
