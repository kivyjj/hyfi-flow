import pandas as pd
from config import config
from pathlib import Path
import hyfi_flow.utils as utils
from hyfi_flow.trainer import Trainer
from torch.utils.data import DataLoader, random_split
import random
import numpy as np
import torch
import os

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == '__main__':
    set_seed(42)
    input_path_table = Path(config.data_path_table).resolve()
    input_path_seq = Path(config.data_path_seq).resolve()
    data_df_table = pd.read_csv(input_path_table)
    data_df_seq = pd.read_csv(input_path_seq)

    df_table_cleaned = data_df_table.dropna()
    df_seq_cleaned = data_df_seq.dropna()
    dataset, system = utils.create_system(df_table_cleaned, df_seq_cleaned)
    train_size = int(0.8 * len(dataset))

    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    all_dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
    trainer = Trainer(system)
    # trainer.train(train_loader, val_loader, all_dataloader)

    ckpt_path = Path(config.save_dir + "/checkpoints/best_model_fm.pt").resolve()
    if os.path.exists(ckpt_path):
        print(f"Loading checkpoint from {ckpt_path}...")
        trainer.load_checkpoint(ckpt_path)

    trainer.validate_dependency_behavior(all_dataloader)

    # Profile-state contrast (new protocol; no model weights required):
    #   python run_scenario_contrast.py --dataname private
    #   python run_scenario_contrast.py --dataname home_credit --max_real_n 30000
    #   python run_scenario_contrast.py --dataname fannie_mae --skip_noise
    # trainer.validate_scenario_contrast()  # prints the same reminder





