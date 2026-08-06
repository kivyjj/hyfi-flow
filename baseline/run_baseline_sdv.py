import numpy as np
import pandas as pd
import time
import os
import wandb
from pathlib import Path
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
from sdv.metadata import Metadata

from baseline_utils import create_flattened_baseline_data, parse_ctgan_output, save_mixed_data_to_csv
from evaluate_synthetic_data import evaluate_generation_metrics
from config import config
from finflow.data_preprocess.hybriddata_preprocessor import HybridDataPreprocessor
import finflow.utils as utils
from evaluate_tstr import evaluate_ml_efficacy_tstr

def run_ctgan_baseline(real_num, real_cat, real_seq, real_mask, config, preprocessor):
    # 1. 初始化 Wandb
    wandb.init(
        project="FinFlow-Gate-Synthesis_FM",
        name="Baseline_CTGAN",
        config={
            "Model": "CTGAN",
            "Epochs": config.epochs,
            "Batch_Size": config.batch_size
        }
    )

    # 2. 数据展平与 Metadata 推断
    print(">> 正在展平 3D 混合数据以适配 CTGAN...")
    # CTGAN 训练只能吃归一化的数据
    df_train = create_flattened_baseline_data(real_num, real_cat, real_seq, real_mask)

    print(">> 正在构建 Metadata...")
    metadata = Metadata()
    table_name = 'financial_hybrid_data'
    metadata.add_table(table_name=table_name)

    for col in df_train.columns:
        if col.startswith('cat_'):
            metadata.add_column(table_name=table_name, column_name=col, sdtype='categorical')
        else:
            metadata.add_column(table_name=table_name, column_name=col, sdtype='numerical',
                                computer_representation='Float')

    # 3. 训练 CTGAN
    print(f">> 开始训练 CTGAN (特征维度: {df_train.shape[1]})...")
    synthesizer = CTGANSynthesizer(metadata, epochs=config.epochs, batch_size=config.batch_size - 4, verbose=True)

    start_time = time.time()
    synthesizer.fit(df_train)
    train_time = time.time() - start_time
    print(f"🎉 CTGAN 训练完成！耗时: {train_time / 60:.2f} 分钟")

    # 4. 生成数据
    num_samples = real_num.shape[0]
    print(f">> 正在生成 {num_samples} 条合成数据...")
    fake_df = synthesizer.sample(num_rows=num_samples)

    # 5. 折叠回 3D
    fake_num, fake_cat, fake_seq = parse_ctgan_output(
        fake_df,
        num_dim=real_num.shape[1],
        cat_dim=real_cat.shape[1],
        seq_len=real_seq.shape[1],
        seq_feats=real_seq.shape[2]
    )

    print(">> 正在执行反归一化，恢复真实物理量级...")
    # 真实数据反归一化
    real_num_inv_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, real_num, config.num_columns)
    real_num_inv = np.column_stack([real_num_inv_dict[col] for col in config.num_columns])
    real_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, real_seq, config.seq_columns)

    # 生成数据反归一化
    fake_num_inv_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, fake_num, config.num_columns)
    fake_num_inv = np.column_stack([fake_num_inv_dict[col] for col in config.num_columns])
    fake_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, fake_seq, config.seq_columns)

    save_mixed_data_to_csv(fake_num_inv, fake_cat, fake_seq_inv)

    # 6. 调用统一神级评估引擎
    metrics = evaluate_generation_metrics(
        real_num_inv, real_cat, real_seq_inv, real_mask,
        fake_num_inv, fake_cat, fake_seq_inv
    )
    evaluate_ml_efficacy_tstr(real_num_inv, real_cat, real_seq_inv, real_mask, fake_num_inv, fake_cat, fake_seq, config.target_col_idx, config.is_categorical_target)

    # 7. 将指标打入 Wandb (键名必须和主模型对齐)
    wandb.log({
        "Metrics_Synthesis/Tabular_Cat_TVD": metrics['tab_cat_tvd'],
        "Metrics_SDMetrics/Column_Shapes": metrics['sdv_shape_score'],
        "Metrics_SDMetrics/Pair_Trends": metrics['sdv_trend_score'],
        "Metrics_Synthesis/Sequence_ACF": metrics['seq_acf_mae'],
        "Metrics_Synthesis/B-CMHD": metrics['cross_modal_corr_diff'],
        "Metrics_Synthesis/Joint_Diversity_Ratio": metrics['joint_div_ratio'],
        "Train_Time_Seconds": train_time
    })

    print(f"✅ Baseline 评估完成并上传！")
    wandb.finish()

def run_tvae_baseline(real_num, real_cat, real_seq, real_mask, config, preprocessor):
    # 1. 初始化 Wandb
    wandb.init(
        project="FinFlow-Gate-Synthesis_FM",
        name="Baseline_TVAE",
        config={
            "Model": "TVAE",
            "Epochs": config.epochs,
            "Batch_Size": config.batch_size - 4
        }
    )

    # 2. 数据展平与 Metadata 推断
    print(">> 正在展平 3D 混合数据以适配 TVAE...")
    # CTGAN 训练只能吃归一化的数据
    df_train = create_flattened_baseline_data(real_num, real_cat, real_seq, real_mask)

    print(">> 正在构建 Metadata...")
    metadata = Metadata()
    table_name = 'financial_hybrid_data'
    metadata.add_table(table_name=table_name)

    for col in df_train.columns:
        if col.startswith('cat_'):
            metadata.add_column(table_name=table_name, column_name=col, sdtype='categorical')
        else:
            metadata.add_column(table_name=table_name, column_name=col, sdtype='numerical',
                                computer_representation='Float')

    # 3. 训练 TVAE
    print(f">> 开始训练 TVAE (特征维度: {df_train.shape[1]})...")
    synthesizer = TVAESynthesizer(metadata, epochs=config.epochs, batch_size=config.batch_size - 4, verbose=True)

    start_time = time.time()
    synthesizer.fit(df_train)
    train_time = time.time() - start_time
    print(f"🎉 TVAE 训练完成！耗时: {train_time / 60:.2f} 分钟")

    # 4. 生成数据
    num_samples = real_num.shape[0]
    print(f">> 正在生成 {num_samples} 条合成数据...")
    fake_df = synthesizer.sample(num_rows=num_samples)

    # 5. 折叠回 3D
    fake_num, fake_cat, fake_seq = parse_ctgan_output(
        fake_df,
        num_dim=real_num.shape[1],
        cat_dim=real_cat.shape[1],
        seq_len=real_seq.shape[1],
        seq_feats=real_seq.shape[2]
    )

    print(">> 正在执行反归一化，恢复真实物理量级...")
    # 真实数据反归一化
    real_num_inv_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, real_num,
                                                               config.num_columns)
    real_num_inv = np.column_stack([real_num_inv_dict[col] for col in config.num_columns])
    real_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, real_seq, config.seq_columns)

    # 生成数据反归一化
    fake_num_inv_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, fake_num,
                                                               config.num_columns)
    fake_num_inv = np.column_stack([fake_num_inv_dict[col] for col in config.num_columns])
    fake_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, fake_seq, config.seq_columns)

    save_mixed_data_to_csv(fake_num_inv, fake_cat, fake_seq_inv)

    # 6. 调用统一神级评估引擎
    metrics = evaluate_generation_metrics(
        real_num_inv, real_cat, real_seq_inv, real_mask,
        fake_num_inv, fake_cat, fake_seq_inv
    )
    evaluate_ml_efficacy_tstr(real_num_inv, real_cat, real_seq_inv, real_mask, fake_num_inv, fake_cat, fake_seq, config.target_col_idx, config.is_categorical_target)

    # 7. 将指标打入 Wandb (键名必须和主模型对齐)
    wandb.log({
        "Metrics_Synthesis/Tabular_Cat_TVD": metrics['tab_cat_tvd'],
        "Metrics_SDMetrics/Column_Shapes": metrics['sdv_shape_score'],
        "Metrics_SDMetrics/Pair_Trends": metrics['sdv_trend_score'],
        "Metrics_Synthesis/Sequence_ACF": metrics['seq_acf_mae'],
        "Metrics_Synthesis/B-CMHD": metrics['cross_modal_corr_diff'],
        "Metrics_Synthesis/Joint_Diversity_Ratio": metrics['joint_div_ratio'],
        "Train_Time_Seconds": train_time
    })

    print(f"✅ Baseline 评估完成并上传！")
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
    run_ctgan_baseline(table_numerical, table_categorical, seq_features, seq_padding_masks, config, preprocessor)
    # run_tvae_baseline(table_numerical, table_categorical, seq_features, seq_padding_masks, config, preprocessor)
