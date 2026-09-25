import numpy as np
import torch
from config import config
from hyfi_flow.data_preprocess.hybriddata_preprocessor import HybridDataPreprocessor
from hyfi_flow.modules.hybrid_data_encoder import HybridDataEncoder
from hyfi_flow.data_preprocess.hybrid_dataset import HybridDataset
from hyfi_flow.modules.vector_field import ContinuousVectorField
from hyfi_flow.modules.hybrid_data_decoder import HybridDataDecoder
from hyfi_flow.flow_matching_system import FlowMatchingSystem
import pandas as pd
from typing import Tuple
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import os



def create_system(df_table: pd.DataFrame, df_seq: pd.DataFrame):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset, encoder, decoder = df_to_latent(df_table, df_seq)
    vector_field = ContinuousVectorField(device)

    system = FlowMatchingSystem(
        encoder=encoder,
        decoder=decoder,
        vector_field=vector_field
    )

    return dataset, system

def df_to_latent(
        df_table: pd.DataFrame,
        df_seq: pd.DataFrame
) -> Tuple[np.ndarray, HybridDataEncoder]:
    preprocessor = HybridDataPreprocessor()
    table_numerical, table_categorical, seq_features, seq_padding_masks, cat_cardinalities, cat_encoders, num_scalers, seq_scalers = preprocessor.fit_transform(
        df_table,
        df_seq,
        id_col=config.id_col,
        seq_col=config.seq_col,
        seq_columns=config.seq_columns
    )
    config.table_num_dim = table_numerical.shape[1]
    config.table_cat_dim = table_categorical.shape[1]
    config.seq_len = seq_features.shape[1]
    config.seq_dim = seq_features.shape[2]

    hbdataset = HybridDataset(table_numerical, table_categorical, seq_features, seq_padding_masks, cat_cardinalities)

    encoder = HybridDataEncoder(table_categorical.shape[1], num_scalers, cat_encoders, seq_scalers, cat_cardinalities, table_numerical.shape[1], seq_features.shape[2], seq_features.shape[1])
    decoder = HybridDataDecoder(table_categorical.shape[1], cat_cardinalities, table_numerical.shape[1], seq_features.shape[2], seq_features.shape[1])

    return hbdataset, encoder, decoder

def decode_output_to_labels(cat_encoders, cat_indices, cat_columns):
    decoded_results = {}
    for i, col_name in enumerate(cat_columns):
        pred_indices = cat_indices[:, i]
        if isinstance(pred_indices, torch.Tensor):
            pred_indices_np = pred_indices.detach().cpu().numpy().astype(int)
        else:
            pred_indices_np = np.array(pred_indices).astype(int)

        num_classes = len(cat_encoders[col_name].classes_)
        pred_indices_np = np.clip(pred_indices_np, 0, num_classes - 1)

        real_labels = cat_encoders[col_name].inverse_transform(pred_indices_np)
        decoded_results[col_name] = real_labels

    return decoded_results

def inverse_transform_table_num(num_scalers, fake_table_num, num_cols):
    restored_data = {}

    for i, col in enumerate(num_cols):
        if col == config.id_col:
            continue
        col_data = fake_table_num[:, i].reshape(-1, 1)
        scaler = num_scalers[col]
        original_data = scaler.inverse_transform(col_data)
        restored_data[col] = original_data.flatten()

    return restored_data


def inverse_transform_sequence(seq_scalers, seq_data_3d, seq_columns):
    batch_size, seq_len, num_feats = seq_data_3d.shape
    restored_seq = np.zeros_like(seq_data_3d)

    for f, col in enumerate(seq_columns):
        if col in seq_scalers:
            scaler = seq_scalers[col]
            feat_data = seq_data_3d[:, :, f].reshape(-1, 1)
            restored_feat = scaler.inverse_transform(feat_data).reshape(batch_size, seq_len)
            restored_seq[:, :, f] = restored_feat
        else:
            restored_seq[:, :, f] = seq_data_3d[:, :, f]

    return restored_seq

def showFigure():
    sns.set_style("whitegrid")  # 加一点淡淡的网格线，帮助审稿人看趋势
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['axes.linewidth'] = 1.2

    def smooth(y, box_pts=5):
        """简单的滑动平均平滑"""
        box = np.ones(box_pts) / box_pts
        y_smooth = np.convolve(y, box, mode='same')
        y_smooth[:box_pts] = y[:box_pts]
        y_smooth[-box_pts:] = y[-box_pts:]
        return y_smooth

    def load_wb_csv(csv_path):
        df = pd.read_csv(csv_path)
        val_cols = [c for c in df.columns if c not in ['Step', 'MIN', 'MAX']]
        if len(val_cols) > 0:
            y_values = df[val_cols[0]].values
        else:
            y_values = df.iloc[:, -1].values
        return y_values

    # ---------------------------------------------------------
    # 读取 W&B 下载的真实 CSV 数据
    # ---------------------------------------------------------
    # 1. Home Credit 真实数据 (主 Benchmark)
    hc_tot_train = load_wb_csv(config.wandb_csv_path + 'hc_train_loss.csv')
    hc_tot_val = load_wb_csv(config.wandb_csv_path + 'hc_val_loss.csv')
    hc_recon = load_wb_csv(config.wandb_csv_path + 'hc_recon_loss.csv')
    hc_flow = load_wb_csv(config.wandb_csv_path + 'hc_flow_loss.csv')
    hc_dist = load_wb_csv(config.wandb_csv_path + 'hc_dist_loss.csv')
    steps_hc = np.arange(len(hc_tot_train))

    # 2. Fannie Mae 真实数据
    fm_tot_train = load_wb_csv(config.wandb_csv_path + 'fm_train_loss.csv')
    fm_tot_val = load_wb_csv(config.wandb_csv_path + 'fm_val_loss.csv')
    fm_recon = load_wb_csv(config.wandb_csv_path + 'fm_recon_loss.csv')
    fm_flow = load_wb_csv(config.wandb_csv_path + 'fm_flow_loss.csv')
    fm_dist = load_wb_csv(config.wandb_csv_path + 'fm_dist_loss.csv')
    steps_fm = np.arange(len(fm_tot_train))

    # 3. Private Data 真实数据
    pv_tot_train = load_wb_csv(config.wandb_csv_path + 'pv_train_loss.csv')
    pv_tot_val = load_wb_csv(config.wandb_csv_path + 'pv_val_loss.csv')
    pv_recon = load_wb_csv(config.wandb_csv_path + 'pv_recon_loss.csv')
    pv_flow = load_wb_csv(config.wandb_csv_path + 'pv_flow_loss.csv')
    pv_dist = load_wb_csv(config.wandb_csv_path + 'pv_dist_loss.csv')
    steps_pv = np.arange(len(pv_tot_train))

    # ---------------------------------------------------------
    # 开始画 3x4 的大图
    # ---------------------------------------------------------
    fig, axes = plt.subplots(3, 4, figsize=(22, 13.5))

    color_train = '#1f77b4'  # 科技蓝
    color_val = '#ff7f0e'    # 活力橙
    color_recon = '#2ca02c'  # 护眼绿
    color_flow = '#d62728'   # 警告红
    color_dist = '#9467bd'   # 高级紫

    # ==================== 第 1 行：Home Credit (Main Benchmark) ====================
    ax = axes[0, 0]
    ax.plot(steps_hc, smooth(hc_tot_train), label='Training Loss', color=color_train, linewidth=2.5)
    ax.plot(steps_hc, smooth(hc_tot_val), label='Validation Loss', color=color_val, linewidth=2.5, linestyle='--')
    ax.set_title("(a) Total Convergence (Home Credit)", fontweight='bold', fontsize=13)
    ax.set_ylabel("Total Loss", fontsize=12)
    ax.legend(frameon=True)

    ax = axes[0, 1]
    ax.plot(steps_hc, hc_recon, label='Recon Loss', color=color_recon, linewidth=2.5)
    ax.set_ylabel("Recon Loss", color=color_recon, fontsize=12)
    ax.tick_params(axis='y', labelcolor=color_recon)
    ax2 = ax.twinx()
    ax2.plot(steps_hc, hc_flow, label='Flow Loss', color=color_flow, linewidth=2.5, linestyle='-.')
    ax2.set_ylabel("Flow Loss", color=color_flow, fontsize=12)
    ax2.tick_params(axis='y', labelcolor=color_flow)
    ax.set_title("(b) Generative vs. Recon (Train)", fontweight='bold', fontsize=13)

    ax = axes[0, 2]
    ax.plot(steps_hc, hc_dist, color=color_dist, linewidth=2.5)
    ax.set_title("(c) Reg. Dynamics 'Spike' (Train)", fontweight='bold', fontsize=13)
    ax.set_ylabel("Dist. Reg. Loss", fontsize=12)

    ax = axes[0, 3]
    bars = ax.bar(['Latent Gaussian Score'], [0.9608], color=color_train, width=0.3)  # <-- 请填入 Home Credit 真实分数
    ax.set_ylim(0, 1.1)
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=13, fontweight='bold')
    ax.set_title("(d) Latent Manifold Quality", fontweight='bold', fontsize=13)

    # ==================== 第 2 行：Fannie Mae (Public Dataset 2) ====================
    ax = axes[1, 0]
    ax.plot(steps_fm, smooth(fm_tot_train), label='Training Loss', color=color_train, linewidth=2.5)
    ax.plot(steps_fm, smooth(fm_tot_val), label='Validation Loss', color=color_val, linewidth=2.5, linestyle='--')
    ax.set_title("(e) Total Convergence (Fannie Mae)", fontweight='bold', fontsize=13)
    ax.set_ylabel("Total Loss", fontsize=12)

    ax = axes[1, 1]
    ax.plot(steps_fm, fm_recon, color=color_recon, linewidth=2.5)
    ax.set_ylabel("Recon Loss", color=color_recon, fontsize=12)
    ax.tick_params(axis='y', labelcolor=color_recon)
    ax2 = ax.twinx()
    ax2.plot(steps_fm, fm_flow, color=color_flow, linewidth=2.5, linestyle='-.')
    ax2.set_ylabel("Flow Loss", color=color_flow, fontsize=12)
    ax2.tick_params(axis='y', labelcolor=color_flow)
    ax.set_title("(f) Generative vs. Recon (Train)", fontweight='bold', fontsize=13)

    ax = axes[1, 2]
    ax.plot(steps_fm, fm_dist, color=color_dist, linewidth=2.5)
    ax.set_title("(g) Reg. Dynamics 'Spike' (Train)", fontweight='bold', fontsize=13)
    ax.set_ylabel("Dist. Reg. Loss", fontsize=12)

    ax = axes[1, 3]
    bars = ax.bar(['Latent Gaussian Score'], [0.9655], color=color_train, width=0.3)  # <-- 请填入 Fannie Mae 真实分数
    ax.set_ylim(0, 1.1)
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=13, fontweight='bold')
    ax.set_title("(h) Latent Manifold Quality", fontweight='bold', fontsize=13)

    # ==================== 第 3 行：Private Dataset (Proprietary) ====================
    ax = axes[2, 0]
    ax.plot(steps_pv, smooth(pv_tot_train), label='Training Loss', color=color_train, linewidth=2.5)
    ax.plot(steps_pv, smooth(pv_tot_val), label='Validation Loss', color=color_val, linewidth=2.5, linestyle='--')
    ax.set_title("(i) Total Convergence (Private)", fontweight='bold', fontsize=13)
    ax.set_xlabel("Epochs", fontsize=12)
    ax.set_ylabel("Total Loss", fontsize=12)

    ax = axes[2, 1]
    ax.plot(steps_pv, pv_recon, color=color_recon, linewidth=2.5)
    ax.set_ylabel("Recon Loss", color=color_recon, fontsize=12)
    ax.tick_params(axis='y', labelcolor=color_recon)
    ax2 = ax.twinx()
    ax2.plot(steps_pv, pv_flow, color=color_flow, linewidth=2.5, linestyle='-.')
    ax2.set_ylabel("Flow Loss", color=color_flow, fontsize=12)
    ax2.tick_params(axis='y', labelcolor=color_flow)
    ax.set_title("(j) Generative vs. Recon (Train)", fontweight='bold', fontsize=13)
    ax.set_xlabel("Epochs", fontsize=12)

    ax = axes[2, 2]
    ax.plot(steps_pv, pv_dist, color=color_dist, linewidth=2.5)
    ax.set_title("(k) Reg. Dynamics 'Spike' (Train)", fontweight='bold', fontsize=13)
    ax.set_xlabel("Epochs", fontsize=12)
    ax.set_ylabel("Dist. Reg. Loss", fontsize=12)

    ax = axes[2, 3]
    bars = ax.bar(['Latent Gaussian Score'], [0.9724], color=color_train, width=0.3)  # <-- 请填入 Private Data 真实分数
    ax.set_ylim(0, 1.1)
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=13, fontweight='bold')
    ax.set_title("(l) Latent Manifold Quality", fontweight='bold', fontsize=13)

    # ---------------------------------------------------------
    # 全局美化与输出
    # ---------------------------------------------------------
    for ax in axes.flat:
        # 隐藏上方和右侧的边框，保留干净的学术感 (对于使用了 twinx 的子图，保留双侧 Y 轴)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig("training_dynamics_3x4.pdf", dpi=300, bbox_inches='tight')
    plt.show()
    print("✅ 高清训练动态图 (PDF) 绘制完成！")

if __name__ == '__main__':
    showFigure()




