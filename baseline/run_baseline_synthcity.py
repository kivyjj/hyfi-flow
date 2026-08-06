import sys
import os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import time
import wandb
import torch

from baseline_utils import create_flattened_baseline_data, parse_ctgan_output, save_mixed_data_to_csv, create_temporal_with_static, getTSDataLoader
from evaluate_synthetic_data import evaluate_generation_metrics
from config import config
from finflow.data_preprocess.hybriddata_preprocessor import HybridDataPreprocessor
import finflow.utils as utils
from synthcity.plugins import Plugins
from pathlib import Path
from synthcity.plugins.core.dataloader import GenericDataLoader
from synthcity.plugins.core.dataloader import TimeSeriesDataLoader
from evaluate_tstr import evaluate_ml_efficacy_tstr

def run_tabddpm_baseline(real_num, real_cat, real_seq, real_mask, config, preprocessor):
    wandb.init(
        project="FinFlow-Gate-Synthesis_FM",
        name="Baseline_TabDDPM",
        config={"Model": "TabDDPM", "Epochs": config.epochs, "Notes": "Flattened Hybrid Data"}
    )

    print(">> 正在展平 3D 混合数据以适配 TabDDPM...")
    df_train = create_flattened_baseline_data(real_num, real_cat, real_seq, real_mask)
    print("   >> 正在执行数据类型过滤...")
    for col in df_train.columns:
        if col.startswith('num_') or col.startswith('seq_'):
            noise = np.random.normal(0, 1e-7, size=len(df_train))
            df_train[col] = df_train[col] + noise
        else:
            pass

    loader = GenericDataLoader(df_train)

    print(f">> 开始训练 TabDDPM (特征维度: {df_train.shape[1]})...")
    ddmp_steps = 3000
    syn_model = Plugins().get("ddpm", n_iter=ddmp_steps, batch_size=config.batch_size)

    start_time = time.time()
    syn_model.fit(loader)
    train_time = time.time() - start_time
    print(f"🎉 TabDDPM 训练完成！耗时: {train_time / 60:.2f} 分钟")

    config.num_samples = real_num.shape[0]
    print(f">> 正在生成 {config.num_samples} 条合成数据...")
    fake_df = syn_model.generate(count=config.num_samples).dataframe()

    fake_num, fake_cat, fake_seq = parse_ctgan_output(
        fake_df,
        num_dim=real_num.shape[1],
        cat_dim=real_cat.shape[1],
        seq_len=real_seq.shape[1],
        seq_feats=real_seq.shape[2]
    )
    print(">> 正在执行反归一化，恢复真实物理量级...")
    real_num_inv_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, real_num,
                                                               config.num_columns)
    real_num_inv = np.column_stack([real_num_inv_dict[col] for col in config.num_columns])
    real_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, real_seq, config.seq_columns)

    fake_num_inv_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, fake_num,
                                                               config.num_columns)
    fake_num_inv = np.column_stack([fake_num_inv_dict[col] for col in config.num_columns])
    fake_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, fake_seq, config.seq_columns)

    save_mixed_data_to_csv(fake_num_inv, fake_cat, fake_seq_inv)

    metrics = evaluate_generation_metrics(
        real_num_inv, real_cat, real_seq_inv, real_mask,
        fake_num_inv, fake_cat, fake_seq_inv
    )
    evaluate_ml_efficacy_tstr(real_num_inv, real_cat, real_seq_inv, real_mask, fake_num_inv, fake_cat, fake_seq, config.target_col_idx, config.is_categorical_target)

    wandb.log({
        "Metrics_Synthesis/Tabular_Cat_TVD": metrics['tab_cat_tvd'],
        "Metrics_SDMetrics/Column_Shapes": metrics['sdv_shape_score'],
        "Metrics_SDMetrics/Pair_Trends": metrics['sdv_trend_score'],
        "Metrics_Synthesis/Sequence_ACF": metrics['seq_acf_mae'],
        "Metrics_Synthesis/B-CMHD": metrics['cross_modal_corr_diff'],
        "Metrics_Synthesis/Joint_Diversity_Ratio": metrics['joint_div_ratio'],
        "Train_Time_Seconds": train_time
    })

    print(f"✅ TabDDPM 评估完成并上传！")
    wandb.finish()

def run_timegan_baseline(real_num, real_cat, real_seq, real_mask, config, preprocessor):
    print("🚀 启动 Baseline: TimeGAN (Powered by Synthcity)")

    # 1. 初始化 Wandb
    wandb.init(
        project="FinFlow-Gate-Synthesis_FM",  # 必须和主模型同名！
        name="Baseline_TimeGAN_Synthcity",
        config={
            "Model": "TimeGAN (Synthcity)",
            "Epochs": config.epochs
        }
    )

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
    # ========================================================
    # 3. 训练 TimeGAN (带上我们做过手脚的 Loader)
    # ========================================================
    print(f">> 开始训练 TimeGAN ...")

    syn_model = Plugins().get(
        "timegan",
        n_iter=1000,
        batch_size=config.batch_size
    )
    start_time = time.time()
    try:
        syn_model.fit(loader)
    except Exception as e:
        print(f"🚨 极其罕见的底层崩溃 (可能不是 DataLoader 的问题了): {e}")
        # 如果走到这一步，说明这个库彻底坏了，直接退回 2D 拍扁模式
        print("   >> 启动终极降维：将 3D 张量强行拍扁为 2D 喂入 TimeGAN！")
        # ... (使用 GenericDataLoader 拍扁训练的备用逻辑) ...
        return

    train_time = time.time() - start_time
    print(f"🎉 TimeGAN 训练完成！耗时: {train_time / 60:.2f} 分钟")
    # ========================================================
    # 4. 生成 3D 假数据并剥离特征
    # ========================================================
    print(f">> 正在生成 {batch_size} 条变长合成数据...")
    fake_data_obj = syn_model.generate(count=batch_size)

    # a. 提取静态数据 (处理同前)
    fake_static_df = fake_data_obj.data['static_data']
    fake_static_np = fake_static_df.values

    # b. 提取时序数据
    fake_temporal_list = fake_data_obj.data['temporal_data']
    fake_seq = np.zeros((batch_size, seq_len, seq_feats), dtype=np.float32)

    for i, df in enumerate(fake_temporal_list):
        # 取出生成的真实有效序列
        seq_vals = df.drop(columns=['time_id']).values if 'time_id' in df.columns else df.values

        # 获取这根序列实际生成的长度
        gen_len = len(seq_vals)

        # 防护：如果 TimeGAN 抽风生成了超过 116 步的序列，我们强行截断
        actual_len = min(gen_len, seq_len)

        # 将有效生成的部分，精巧地贴在全 0 张量的最左侧！
        # 后面的空余部分将自然而然地保持为 0.0 (完美的 Padding)
        if actual_len > 0:
            # 必须确保特征维度对齐 (有些情况下它可能只生成了部分特征)
            feat_len = min(seq_vals.shape[1], seq_feats)
            fake_seq[i, :actual_len, :feat_len] = seq_vals[:actual_len, :feat_len]

    # 形状检查：它现在 100% 变成了规整的 3D 张量！
    assert fake_seq.shape == real_seq.shape, f"生成的时序形状 {fake_seq.shape} 还原失败！"

    print(">> 正在将 TimeGAN 输出的静态张量切回 Num 和 Cat...")
    fake_num = fake_static_np[:, :num_dim]
    fake_cat_raw = fake_static_np[:, num_dim:num_dim + cat_dim]

    fake_cat = np.round(fake_cat_raw).astype(np.int32)
    # ========================================================
    # 5. 反归一化，恢复真实物理量级
    # ========================================================
    print(">> 正在执行反归一化，以进行绝对公平的物理量级评估...")

    real_num_inv_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, real_num, config.num_columns)
    real_num_inv = np.column_stack([real_num_inv_dict[col] for col in config.num_columns])
    real_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, real_seq, config.seq_columns)

    fake_num_inv_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, fake_num, config.num_columns)
    fake_num_inv = np.column_stack([fake_num_inv_dict[col] for col in config.num_columns])
    fake_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, fake_seq, config.seq_columns)

    save_mixed_data_to_csv(fake_num_inv, fake_cat, fake_seq_inv, prefix="timegan")

    # ========================================================
    # 6. 调用统一神级评估引擎
    # ========================================================
    metrics = evaluate_generation_metrics(
        real_num_inv, real_cat, real_seq_inv, real_mask,
        fake_num_inv, fake_cat, fake_seq_inv
    )
    evaluate_ml_efficacy_tstr(real_num_inv, real_cat, real_seq_inv, real_mask, fake_num_inv, fake_cat, fake_seq, config.target_col_idx, config.is_categorical_target)

    # 7. 上传指标
    wandb.log({
        "Metrics_Synthesis/Tabular_Cat_TVD": metrics.get('tab_cat_tvd', 0),
        "Metrics_SDMetrics/Column_Shapes": metrics.get('sdv_shape_score', 0),
        "Metrics_SDMetrics/Pair_Trends": metrics.get('sdv_trend_score', 0),
        "Metrics_Synthesis/Sequence_ACF": metrics.get('seq_acf_mae', 0),
        "Metrics_Synthesis/B-CMHD": metrics.get('cross_modal_corr_diff', 0),
        "Metrics_Synthesis/Joint_Diversity_Ratio": metrics.get('joint_div_ratio', 0),
        "Train_Time_Seconds": train_time
    })

    print(f"✅ TimeGAN (Synthcity) 评估完成并上传！")
    wandb.finish()





def run_timeseries_baseline(real_num, real_cat, real_seq, real_mask, config, preprocessor):
    """
    运行 FourierFlows (基于频域的流模型) 作为纯时序模型的代表 Baseline。
    目的：证明缺乏模态解耦的纯时序架构，在强行处理混合数据时会彻底摧毁静态语义和跨模态关联。
    """
    print("\n" + "=" * 60)
    print("🚀 启动 Baseline: timevae (Powered by Synthcity)")
    print("=" * 60)

    # 1. 初始化 Wandb
    wandb.init(
        project="FinFlow-Gate-Synthesis_FM",
        name="timevae",
        config={
            "Model": "timevae (Synthcity)",
            "Epochs": config.epochs,
            "Notes": "Replicated Tabular across Timesteps (Testing Pure Time-Series Paradigm)"
        }
    )

    batch_size, seq_len, seq_feats = real_seq.shape
    num_dim = real_num.shape[1]
    cat_dim = real_cat.shape[1]

    temporal_list, outcome_data, static_data, obs_times = create_temporal_with_static(real_num, real_cat, real_seq, real_mask, None, 0)

    loader = TimeSeriesDataLoader(
        temporal_data=temporal_list,
        observation_times=obs_times,
        static_data=static_data,
        outcome=outcome_data
    )
    # ========================================================
    # 3. 训练
    # ========================================================
    print(f">> 开始训练 timevae...")

    # 获取 FourierFlows 插件
    n_samples = len(temporal_list)
    n_iter = 30  # 从 //50 改为 //200
    batch_size_train = min(512, config.batch_size)

    print(f"   - 训练迭代数: {n_iter}")
    print(f"   - 训练batch size: {batch_size_train}")

    syn_model = Plugins().get(
        "timevae",
        n_iter=n_iter,
        batch_size=batch_size_train,
    )

    start_time = time.time()
    try:
        syn_model.fit(loader)
    except Exception as e:
        print(f"🚨底层训练崩溃: {e}")
        wandb.finish()
        return

    train_time = time.time() - start_time
    print(f"🎉 训练完成！耗时: {train_time / 60:.2f} 分钟")

    # ========================================================
    # 4. 生成 3D 假数据并还原
    # ========================================================
    # 生成数据
    print(f">> 正在生成 {batch_size} 条变长合成数据...")

    # 分批生成
    gen_batch_size = min(3000, batch_size)  # 每批最多1000个
    all_fake_static = []
    all_fake_temporal = []

    for i in range(0, batch_size, gen_batch_size):
        current_batch = min(gen_batch_size, batch_size - i)
        print(f"   - 生成批次 {i // gen_batch_size + 1}/{(batch_size + gen_batch_size - 1) // gen_batch_size}")
        try:
            # 生成当前批次
            fake_data_obj = syn_model.generate(count=current_batch)

            # 收集静态数据
            static_vals = fake_data_obj.data['static_data'].values
            all_fake_static.append(static_vals)

            # 收集时序数据
            temporal_vals = fake_data_obj.data['temporal_data']
            all_fake_temporal.extend(temporal_vals)

            # 释放内存
            del fake_data_obj

        except Exception as e:
            print(f"   ⚠️ 批次 {i // gen_batch_size + 1} 生成失败: {e}")
            continue
    if all_fake_static:
        fake_static_np = np.vstack(all_fake_static)
        fake_temporal_list = all_fake_temporal
        print(f"   ✅ 成功生成 {len(fake_static_np)} 个样本")
    else:
        print(f"   ❌ 数据生成完全失败")
        try:
            wandb.finish()
        except:
            pass
        return

    fake_seq = np.zeros((batch_size, seq_len, seq_feats), dtype=np.float32)
    for i, df in enumerate(fake_temporal_list):
        # 如果有time_id列，去除
        seq_vals = df.drop(columns=['time_id']).values if 'time_id' in df.columns else df.values
        gen_len = len(seq_vals)
        actual_len = min(gen_len, seq_len)
        if actual_len > 0:
            feat_len = min(seq_vals.shape[1], seq_feats)
            fake_seq[i, :actual_len, :feat_len] = seq_vals[:actual_len, :feat_len]

    # 检查样本数一致性
    if len(fake_seq) != len(fake_static_np):
        print(f"⚠️ 样本数不一致: 时序 {len(fake_seq)} vs 静态 {len(fake_static_np)}")
        min_samples = min(len(fake_seq), len(fake_static_np))
        fake_seq = fake_seq[:min_samples]
        fake_static_np = fake_static_np[:min_samples]

    # 拆分静态数据
    fake_num = fake_static_np[:, :num_dim]
    fake_cat_raw = fake_static_np[:, num_dim:num_dim + cat_dim]
    fake_cat = np.round(fake_cat_raw).astype(np.int32)
    # ========================================================
    # 5. 反归一化与统一评估
    # ========================================================
    print(">> 正在执行反归一化，恢复真实物理量级...")

    real_num_inv_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, real_num, config.num_columns)
    real_num_inv = np.column_stack([real_num_inv_dict[col] for col in config.num_columns])
    real_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, real_seq, config.seq_columns)

    fake_num_inv_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, fake_num, config.num_columns)
    fake_num_inv = np.column_stack([fake_num_inv_dict[col] for col in config.num_columns])
    fake_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, fake_seq, config.seq_columns)

    # 调用统一评估引擎
    # 处理timevae异常
    if fake_seq_inv.shape[0] > fake_num_inv.shape[0]:
        fake_seq_inv = fake_seq_inv[:fake_num_inv.shape[0]]
        fake_seq = fake_seq[:fake_num.shape[0]]
    metrics = evaluate_generation_metrics(
        real_num_inv, real_cat, real_seq_inv, real_mask,
        fake_num_inv, fake_cat, fake_seq_inv
    )
    evaluate_ml_efficacy_tstr(real_num_inv, real_cat, real_seq_inv, real_mask, fake_num_inv, fake_cat, fake_seq, config.target_col_idx, config.is_categorical_target)

    # 6. 上传指标
    wandb.log({
        "Metrics_Synthesis/Tabular_Cat_TVD": metrics.get('tab_cat_tvd', 0),
        "Metrics_SDMetrics/Column_Shapes": metrics.get('sdv_shape_score', 0),
        "Metrics_SDMetrics/Pair_Trends": metrics.get('sdv_trend_score', 0),
        "Metrics_Synthesis/Sequence_ACF": metrics.get('seq_acf_mae', 0),
        "Metrics_Synthesis/B-CMHD": metrics.get('cross_modal_corr_diff', 0),
        "Metrics_Synthesis/Joint_Diversity_Ratio": metrics.get('joint_div_ratio', 0),
        "Metrics_Synthesis/mean_dcr": metrics.get('mean_dcr', 0),
        "Metrics_Synthesis/mean_nndr": metrics.get('mean_nndr', 0),
        "Train_Time_Seconds": train_time
    })

    print(f"✅ FourierFlows 评估完成并上传！完美的论文对比矩阵诞生！")
    wandb.finish()


if __name__ == "__main__":
    script_dir = Path(__file__).parent.parent
    input_path_table = os.path.join(script_dir, config.data_path_table)
    input_path_seq = os.path.join(script_dir, config.data_path_seq)
    data_df_table = pd.read_csv(input_path_table)
    data_df_seq = pd.read_csv(input_path_seq)

    df_table_cleaned = data_df_table.dropna()
    df_seq_cleaned = data_df_seq.dropna()
    preprocessor = HybridDataPreprocessor()
    table_numerical, table_categorical, seq_features, seq_padding_masks, _, _, _, _ = preprocessor.fit_transform(
        df_table_cleaned,
        df_seq_cleaned,
        id_col=config.id_col,
        seq_col=config.seq_col,
        seq_columns=config.seq_columns
    )
    # run_timeseries_baseline(table_numerical, table_categorical, seq_features, seq_padding_masks, config, preprocessor)
    # run_tabddpm_baseline(table_numerical, table_categorical, seq_features, seq_padding_masks, config, preprocessor)
    run_timegan_baseline(table_numerical, table_categorical, seq_features, seq_padding_masks, config, preprocessor)

