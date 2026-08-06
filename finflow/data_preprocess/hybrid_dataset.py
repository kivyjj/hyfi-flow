import torch
from torch.utils.data import Dataset
import numpy as np
class HybridDataset(Dataset):
    def __init__(self, table_num_features: np.ndarray, table_cat_features: np.ndarray, seq_features: np.ndarray, seq_padding_masks: np.ndarray, cat_cardinalities: np.ndarray):
        self.table_num_features = torch.FloatTensor(table_num_features)
        self.table_cat_features = torch.tensor(table_cat_features, dtype=torch.long)
        self.seq_features = torch.FloatTensor(seq_features)
        self.seq_padding_masks = torch.FloatTensor(seq_padding_masks)
        self.cat_cardinalities = torch.tensor(cat_cardinalities, dtype=torch.long)
        self.num_cols_count = table_num_features.shape[1]

    def __len__(self):
        return len(self.table_num_features)

    def __getitem__(self, idx):
        return {
            'table_num': self.table_num_features[idx],
            'table_cat': self.table_cat_features[idx],
            'sequence': self.seq_features[idx],
            'seq_padding_mask': self.seq_padding_masks[idx],
            'cat_cardinalities': self.cat_cardinalities
        }
