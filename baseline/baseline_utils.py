import numpy as np
import pandas as pd
import torch
from synthcity.plugins.core.dataloader import TimeSeriesDataLoader

def create_flattened_baseline_data(table_num, table_cat, seq_data, seq_mask=None):
    """
    将 3D 时序数据展平，并与静态表格拼接，生成可用于 CTGAN/XGBoost 等传统模型的 2D DataFrame。

    参数:
        table_num (np.ndarray / torch.Tensor): [Batch, Num_Features]
        table_cat (np.ndarray / torch.Tensor): [Batch, Cat_Features]
        seq_data (np.ndarray / torch.Tensor): [Batch, Seq_Len, Seq_Features]
        seq_mask (np.ndarray / torch.Tensor, 可选): [Batch, Seq_Len]
    返回:
        pd.DataFrame: 展平后的 2D Pandas 数据框
    """
    # 1. 确保全部转换为 NumPy 数组
    if isinstance(table_num, torch.Tensor): table_num = table_num.cpu().numpy()
    if isinstance(table_cat, torch.Tensor): table_cat = table_cat.cpu().numpy()
    if isinstance(seq_data, torch.Tensor): seq_data = seq_data.cpu().numpy()
    if isinstance(seq_mask, torch.Tensor) and seq_mask is not None: seq_mask = seq_mask.cpu().numpy()

    batch_size, seq_len, seq_feats = seq_data.shape

    # 2. 如果有时序掩码 (Padding Mask)，把填充的无用步骤置为 0，防止模型学习垃圾信息
    if seq_mask is not None:
        # seq_mask 形状是 [Batch, Seq_Len]，扩展成 [Batch, Seq_Len, 1] 才能广播相乘
        seq_pad_mask = np.expand_dims(seq_mask, axis=-1)
        seq_data = seq_data * seq_pad_mask

    # ==========================================
    # 3. 【核心操作】：将 3D 时序拍扁成 2D
    # 从 [Batch, 100, 4] 变成 [Batch, 400]
    # ==========================================
    flattened_seq = seq_data.reshape(batch_size, -1)

    # 4. 横向拼接所有特征：[Batch, Num + Cat + Flattened_Seq]
    hybrid_2d_matrix = np.hstack([table_num, table_cat, flattened_seq])

    # ==========================================
    # 5. 构造 Pandas DataFrame (为了能喂给 CTGAN/SDV)
    # 为每一列生成清晰的名字，方便后续解析
    # ==========================================
    col_names = []

    # 连续数值列名
    for i in range(table_num.shape[1]):
        col_names.append(f"num_{i}")

    # 离散类别列名
    for i in range(table_cat.shape[1]):
        col_names.append(f"cat_{i}")

    # 时序特征列名 (命名规则: seq_step{时间步}_feat{特征索引})
    for t in range(seq_len):
        for f in range(seq_feats):
            col_names.append(f"seq_step{t}_feat{f}")

    df_hybrid = pd.DataFrame(hybrid_2d_matrix, columns=col_names)

    for i in range(table_cat.shape[1]):
        df_hybrid[f"cat_{i}"] = df_hybrid[f"cat_{i}"].astype(int).astype(str)

    return df_hybrid

def getTSDataLoader(real_cat, real_num, real_seq):
    batch_size, seq_len, seq_feats = real_seq.shape
    num_dim = real_num.shape[1]
    cat_dim = real_cat.shape[1]
    # ========================================================
    # 2. 构造 TimeGAN 专用的 3D 混合张量
    # ========================================================
    print(">> 正在将静态表格和时序 3D 张量封装为 Synthcity 专用的 TimeSeries 格式...")
    # a. 将静态数据合并
    real_tab_combined = np.hstack([real_num, real_cat.astype(float)])
    static_cols = [f"static_{i}" for i in range(real_tab_combined.shape[1])]
    static_df = pd.DataFrame(real_tab_combined, columns=static_cols)
    # b. 构造动态数据和观察时间
    temporal_list = []
    temporal_cols = [f"seq_feat_{i}" for i in range(seq_feats)]
    for i in range(batch_size):
        customer_seq = real_seq[i, :, :]
        df_seq = pd.DataFrame(customer_seq, columns=temporal_cols)

        # 强制加一个时间戳列（虽然我们后来不用它）
        df_seq['time_id'] = np.arange(seq_len)
        temporal_list.append(df_seq)
    # c. 组装终极数据加载器
    obs_times = [np.arange(seq_len) for _ in range(batch_size)]
    outcome_data = static_df.iloc[:, [-1]]
    loader = TimeSeriesDataLoader(
        temporal_data=temporal_list,
        observation_times=obs_times,
        static_data=static_df,
        outcome=outcome_data
    )
    return batch_size, cat_dim, loader, num_dim, seq_feats, seq_len

def create_temporal_with_static(table_num, table_cat, seq_data, seq_mask=None, outcome=None, outcome_col_idx=-1):

    if isinstance(table_num, torch.Tensor):
        table_num = table_num.cpu().numpy()
    if isinstance(table_cat, torch.Tensor):
        table_cat = table_cat.cpu().numpy()
    if isinstance(seq_data, torch.Tensor):
        seq_data = seq_data.cpu().numpy()
    if seq_mask is not None and isinstance(seq_mask, torch.Tensor):
        seq_mask = seq_mask.cpu().numpy()

    batch_size, seq_len, seq_feats = seq_data.shape
    num_dim = table_num.shape[1]
    cat_dim = table_cat.shape[1]

    static_combined = np.hstack([table_num, table_cat])

    static_cols = []
    for i in range(num_dim):
        static_cols.append(f"num_{i}")
    for i in range(cat_dim):
        static_cols.append(f"cat_{i}")

    static_data = pd.DataFrame(static_combined, columns=static_cols)

    outcome_data = None

    if outcome is not None:
        if isinstance(outcome, torch.Tensor):
            outcome = outcome.cpu().numpy()
        if isinstance(outcome, np.ndarray):
            if outcome.ndim == 1:
                outcome = outcome.reshape(-1, 1)
            outcome_data = pd.DataFrame(outcome, columns=['outcome'])
        elif isinstance(outcome, pd.DataFrame):
            outcome_data = outcome
        elif isinstance(outcome, pd.Series):
            outcome_data = pd.DataFrame(outcome.values, columns=['outcome'])
    else:
        if static_combined.shape[1] > 0:
            outcome_array = static_combined[:, [outcome_col_idx]]
            outcome_data = pd.DataFrame(outcome_array, columns=['outcome'])

    temporal_cols = [f"seq_step_feat_{i}" for i in range(seq_feats)]

    if seq_mask is not None:
        seq_pad_mask = np.expand_dims(seq_mask, axis=-1)
        seq_data = seq_data * seq_pad_mask

    temporal_list = []
    obs_times = []
    for i in range(batch_size):
        if seq_mask is not None:
            valid_idx = np.where(seq_mask[i] == 1)[0]
            if len(valid_idx) == 0:
                valid_idx = np.array([0])
            dynamic_data = seq_data[i, valid_idx, :]
            obs_times.append(valid_idx)
        else:
            dynamic_data = seq_data[i, :, :]
            obs_times.append(np.arange(seq_len))

        df = pd.DataFrame(dynamic_data, columns=temporal_cols)
        df['time_id'] = np.arange(len(dynamic_data))
        temporal_list.append(df)

    return temporal_list, outcome_data, static_data, obs_times

def parse_ctgan_output(df_fake, num_dim, cat_dim, seq_len, seq_feats):
    fake_num = df_fake[[f"num_{i}" for i in range(num_dim)]].values.astype(np.float32)
    fake_cat = df_fake[[f"cat_{i}" for i in range(cat_dim)]].values.astype(np.int32)

    # 提取时序特征列
    seq_cols = []
    for t in range(seq_len):
        for f in range(seq_feats):
            seq_cols.append(f"seq_step{t}_feat{f}")

    flat_seq = df_fake[seq_cols].values.astype(np.float32)
    batch_size = flat_seq.shape[0]

    # 重新塑形成 [Batch, Seq_Len, Seq_Feats]
    fake_seq = flat_seq.reshape(batch_size, seq_len, seq_feats)

    return fake_num, fake_cat, fake_seq

def save_mixed_data_to_csv(fake_num, fake_cat, fake_seq, output_dir="./output", prefix="synthetic"):
    """
    将 CTGAN 生成的三部分数据分别保存为 CSV

    Parameters:
        fake_num: [Batch, num_dim] 数值型数组
        fake_cat: [Batch, cat_dim] 类别型数组
        fake_seq: [Batch, seq_len, seq_feats] 时序数组
        output_dir: 输出目录
        prefix: 文件名前缀
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    # 1. 保存数值型数据
    num_df = pd.DataFrame(
        fake_num,
        columns=[f"num_{i}" for i in range(fake_num.shape[1])]
    )
    num_path = f"{output_dir}/{prefix}_numerical.csv"
    num_df.to_csv(num_path, index=False)
    print(f"✅ 数值型数据保存成功")

    # 2. 保存类别型数据
    cat_df = pd.DataFrame(
        fake_cat,
        columns=[f"cat_{i}" for i in range(fake_cat.shape[1])]
    )
    cat_path = f"{output_dir}/{prefix}_categorical.csv"
    cat_df.to_csv(cat_path, index=False)
    print(f"✅ 类别型数据保存成功")

    # 3. 保存时序数据
    seq_path = f"{output_dir}/{prefix}_sequential.npy"
    np.save(seq_path, fake_seq)
    print(f"时序数据保存成功")
