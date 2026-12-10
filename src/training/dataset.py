import sqlite3
import pandas as pd
import torch
from torch.utils.data import Dataset
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
DB_PATH = os.path.join(ROOT_DIR, "data", "battery_telemetry.db")


class BatteryTelemetryDataset(Dataset):
    def __init__(self):
        conn = sqlite3.connect(DB_PATH)
        self.df = pd.read_sql("SELECT * FROM telemetry", conn)
        conn.close()

        self.t = torch.tensor(self.df['timestamp'].values, dtype=torch.float32).view(-1, 1)
        self.I = torch.tensor(self.df['current_a'].values, dtype=torch.float32).view(-1, 1)
        self.T_surf = torch.tensor(self.df['temp_surface_k'].values, dtype=torch.float32).view(-1, 1)
        self.T_core = torch.tensor(self.df['temp_core_k'].values, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return self.t[idx], self.I[idx], self.T_surf[idx], self.T_core[idx]