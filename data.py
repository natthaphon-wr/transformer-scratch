import pandas as pd
import torch
from torch.utils.data import Dataset


class CustomDataset(Dataset):
  def __init__(self, csv_path):
    df = pd.read_csv(csv_path)
    token_columns = [f'token_{i:02d}' for i in range(1, 21)]
    mask_columns = [f'mask_{i:02d}' for i in range(1, 21)]

    self.tokens = torch.tensor(df[token_columns].values.tolist())
    self.masks = torch.tensor(df[mask_columns].values.tolist())
    self.labels = torch.tensor(df['label'].values.tolist())

  def __len__(self):
    return len(self.labels)

  def __getitem__(self, idx):
    return self.tokens[idx], self.masks[idx], self.labels[idx]
