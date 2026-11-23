import sys
import os
import time
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import wandb

# ==============================================================================
# 环境与路径配置
# ==============================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from synthcity.plugins import Plugins
from synthcity.plugins.core.dataloader import GenericDataLoader, TimeSeriesDataLoader
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
from sdv.metadata import Metadata

from baseline_utils import (
    create_flattened_baseline_data,
    parse_ctgan_output,
    save_mixed_data_to_csv,
    create_temporal_with_static
)
from evaluate_synthetic_data import evaluate_generation_metrics
from evaluate_tstr import evaluate_ml_efficacy_tstr
from config import config
from hyfi_flow.data_preprocess.hybriddata_preprocessor import HybridDataPreprocessor
import hyfi_flow.utils as utils


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def inverse_transform_all(real_num, real_seq, fake_num, fake_seq, preprocessor, config):
    real_num_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, real_num, config.num_columns)
    real_num_inv = np.column_stack([real_num_dict[col] for col in config.num_columns])
    real_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, real_seq, config.seq_columns)

    fake_num_dict = utils.inverse_transform_table_num(preprocessor.table_scalers, fake_num, config.num_columns)
    fake_num_inv = np.column_stack([fake_num_dict[col] for col in config.num_columns])
    fake_seq_inv = utils.inverse_transform_sequence(preprocessor.seq_scalers, fake_seq, config.seq_columns)

    return real_num_inv, real_seq_inv, fake_num_inv, fake_seq_inv


def evaluate_and_log_all(
        real_num_inv, real_cat, real_seq_inv, real_mask,
        fake_num_inv, fake_cat, fake_seq_inv,
        model_name, train_time, gen_time, config
):
    print(f"\n📊 model: [{model_name}] ")

    save_mixed_data_to_csv(fake_num_inv, fake_cat, fake_seq_inv, prefix=model_name.lower())

    gen_metrics = evaluate_generation_metrics(
        real_num_inv, real_cat, real_seq_inv, real_mask,
        fake_num_inv, fake_cat, fake_seq_inv
    )

    tstr_metrics = evaluate_ml_efficacy_tstr(
        real_num_inv, real_cat, real_seq_inv, real_mask,
        fake_num_inv, fake_cat, fake_seq_inv,
        config.target_col_idx, config.is_categorical_target
    )

    log_payload = {
        "Efficiency/Train_Time_Seconds": train_time,
        "Efficiency/Gen_Time_Seconds": gen_time,
        "Efficiency/Total_Time_Seconds": train_time + gen_time,

        "Metrics_Synthesis/Tabular_Cat_TVD": gen_metrics.get('tab_cat_tvd', 0.0),
        "Metrics_SDMetrics/Column_Shapes": gen_metrics.get('sdv_shape_score', 0.0),
        "Metrics_SDMetrics/Pair_Trends": gen_metrics.get('sdv_trend_score', 0.0),
        "Metrics_Synthesis/Sequence_ACF": gen_metrics.get('seq_acf_mae', 0.0),
        "Metrics_Synthesis/BDHD": gen_metrics.get('cross_modal_corr_diff', 0.0),
        "Metrics_Synthesis/Joint_Diversity_Ratio": gen_metrics.get('joint_div_ratio', 0.0),

        "Metrics_Privacy/Mean_DCR": gen_metrics.get('mean_dcr', 0.0),
        "Metrics_Privacy/Mean_NNDR": gen_metrics.get('mean_nndr', 0.0),

        "Metrics_TSTR/TRTR_Score": tstr_metrics.get('trtr_score', 0.0),
        "Metrics_TSTR/TSTR_Score": tstr_metrics.get('tstr_score', 0.0),
        "Metrics_TSTR/Utility_Retention": tstr_metrics.get('utility_retention', 0.0)
    }

    wandb.log(log_payload)

    print(f"✅ [{model_name}] evaluation complete！")
    print(f"   ⏱️  training time: {train_time:.2f}s | generation time: {gen_time:.2f}s")
    print(f"   📈 SDV Shape Score: {gen_metrics.get('sdv_shape_score', 0):.4f}")
    print(f"   📈 BDHD: {gen_metrics.get('cross_modal_corr_diff', 0):.4f}")
    print(
        f"   🎯 TSTR retention: {tstr_metrics.get('utility_retention', 0) * 100:.2f}% (TSTR: {tstr_metrics.get('tstr_score', 0):.4f} vs TRTR: {tstr_metrics.get('trtr_score', 0):.4f})")
    wandb.finish()


def run_sdv_baseline(model_type, real_num, real_cat, real_seq, real_mask, config, preprocessor):
    """1. SDV Baseline"""
    assert model_type in ["CTGAN", "TVAE"]
    synthesizer_cls = CTGANSynthesizer if model_type == "CTGAN" else TVAESynthesizer
    epochs = getattr(config, 'epochs', 60)

    wandb.init(
        project="HyFi-Flow-Gate-Synthesis_FM",
        name=f"Baseline_{model_type}_{config.dataname}",
        config={"Model": model_type, "Epochs": epochs, "Batch_Size": config.batch_size}
    )

    print("\n" + "=" * 60 + f"\n🚀 start Baseline: {model_type} (SDV, Epochs: {epochs})\n" + "=" * 60)

    df_train = create_flattened_baseline_data(real_num, real_cat, real_seq, real_mask)
    metadata = Metadata()
    table_name = 'financial_hybrid_data'
    metadata.add_table(table_name=table_name)

    for col in df_train.columns:
        if col.startswith('cat_'):
            metadata.add_column(table_name=table_name, column_name=col, sdtype='categorical')
        else:
            metadata.add_column(table_name=table_name, column_name=col, sdtype='numerical',
                                computer_representation='Float')

    synthesizer = synthesizer_cls(metadata, epochs=epochs, batch_size=max(4, config.batch_size - 4), verbose=True)

    start_train = time.time()
    synthesizer.fit(df_train)
    train_time = time.time() - start_train

    num_samples = real_num.shape[0]
    start_gen = time.time()
    fake_df = synthesizer.sample(num_rows=num_samples)
    gen_time = time.time() - start_gen

    fake_num, fake_cat, fake_seq = parse_ctgan_output(
        fake_df, num_dim=real_num.shape[1], cat_dim=real_cat.shape[1],
        seq_len=real_seq.shape[1], seq_feats=real_seq.shape[2]
    )

    real_num_inv, real_seq_inv, fake_num_inv, fake_seq_inv = inverse_transform_all(
        real_num, real_seq, fake_num, fake_seq, preprocessor, config
    )
    evaluate_and_log_all(
        real_num_inv, real_cat, real_seq_inv, real_mask,
        fake_num_inv, fake_cat, fake_seq_inv,
        model_type, train_time, gen_time, config
    )


def run_tabddpm_baseline(real_num, real_cat, real_seq, real_mask, config, preprocessor):
    """2. TabDDPM Baseline"""
    ddpm_n_iter = getattr(config, 'ddpm_n_iter', 3000)

    wandb.init(
        project="HyFi-Flow-Gate-Synthesis_FM",
        name=f"Baseline_TabDDPM_{config.dataname}",
        config={"Model": "TabDDPM", "Iterations": ddpm_n_iter, "Batch_Size": config.batch_size}
    )

    print("\n" + "=" * 60 + f"\n🚀 start Baseline: TabDDPM (Iterations: {ddpm_n_iter})\n" + "=" * 60)
    df_train = create_flattened_baseline_data(real_num, real_cat, real_seq, real_mask)

    for col in df_train.columns:
        if col.startswith('num_') or col.startswith('seq_'):
            df_train[col] += np.random.normal(0, 1e-7, size=len(df_train))

    loader = GenericDataLoader(df_train)
    syn_model = Plugins().get("ddpm", n_iter=ddpm_n_iter, batch_size=config.batch_size)

    start_train = time.time()
    syn_model.fit(loader)
    train_time = time.time() - start_train

    num_samples = real_num.shape[0]
    start_gen = time.time()
    fake_df = syn_model.generate(count=num_samples).dataframe()
    gen_time = time.time() - start_gen

    fake_num, fake_cat, fake_seq = parse_ctgan_output(
        fake_df, num_dim=real_num.shape[1], cat_dim=real_cat.shape[1],
        seq_len=real_seq.shape[1], seq_feats=real_seq.shape[2]
    )

    real_num_inv, real_seq_inv, fake_num_inv, fake_seq_inv = inverse_transform_all(
        real_num, real_seq, fake_num, fake_seq, preprocessor, config
    )
    evaluate_and_log_all(
        real_num_inv, real_cat, real_seq_inv, real_mask,
        fake_num_inv, fake_cat, fake_seq_inv,
        "TabDDPM", train_time, gen_time, config
    )


def run_synthcity_ts_baseline(model_name, real_num, real_cat, real_seq, real_mask, config, preprocessor):
    """3.  Synthcity 3D Baseline"""
    name_map = {"timegan": "TimeGAN", "fflows": "FourierFlows", "timevae": "TimeVAE"}
    assert model_name in name_map, f"unsupport: {model_name}"
    display_name = name_map[model_name]

    batch_size, seq_len, seq_feats = real_seq.shape
    num_dim, cat_dim = real_num.shape[1], real_cat.shape[1]
    ts_n_iter = getattr(config, 'ts_n_iter', 50)
    batch_size_train = min(512, config.batch_size)

    wandb.init(
        project="HyFi-flow-Gate-Synthesis_FM",
        name=f"Baseline_{display_name}_{config.dataname}",
        config={"Model": f"{display_name} (Synthcity)", "Iterations": ts_n_iter}
    )

    print("\n" + "=" * 60 + f"\n🚀 start Baseline: {display_name} ({model_name}, Iterations: {ts_n_iter})\n" + "=" * 60)

    temporal_list, outcome_data, static_data, obs_times = create_temporal_with_static(
        real_num, real_cat, real_seq, real_mask, None, 0
    )
    loader = TimeSeriesDataLoader(
        temporal_data=temporal_list, observation_times=obs_times,
        static_data=static_data, outcome=outcome_data
    )

    syn_model = Plugins().get(model_name, n_iter=ts_n_iter, batch_size=batch_size_train)

    start_train = time.time()
    try:
        syn_model.fit(loader)
    except Exception as e:
        print(f"🚨 {display_name} failed: {e}")
        wandb.finish()
        return
    train_time = time.time() - start_train

    start_gen = time.time()
    gen_batch_size = min(3000, batch_size)
    all_fake_static, all_fake_temporal = [], []

    for i in range(0, batch_size, gen_batch_size):
        current_batch = min(gen_batch_size, batch_size - i)
        try:
            fake_data_obj = syn_model.generate(count=current_batch)
            all_fake_static.append(fake_data_obj.data['static_data'].values)
            all_fake_temporal.extend(fake_data_obj.data['temporal_data'])
            del fake_data_obj
        except Exception as e:
            print(f"   ⚠️ {display_name} generation failed ({i}/{batch_size}): {e}")
            break

    if not all_fake_static:
        print(f"❌ {display_name} generation failed")
        wandb.finish()
        return

    gen_time = time.time() - start_gen

    fake_static_np = np.vstack(all_fake_static)
    fake_seq = np.zeros((len(all_fake_temporal), seq_len, seq_feats), dtype=np.float32)

    for i, df in enumerate(all_fake_temporal):
        seq_vals = df.drop(columns=['time_id']).values if 'time_id' in df.columns else df.values
        actual_len = min(len(seq_vals), seq_len)
        if actual_len > 0:
            fake_seq[i, :actual_len, :min(seq_vals.shape[1], seq_feats)] = seq_vals[:actual_len,
                                                                           :min(seq_vals.shape[1], seq_feats)]

    min_samples = min(len(fake_seq), len(fake_static_np))
    if len(fake_seq) != len(fake_static_np):
        print(f"⚠️ Fake data samples {min_samples} ")

    fake_seq = fake_seq[:min_samples]
    fake_static_np = fake_static_np[:min_samples]

    fake_num = fake_static_np[:, :num_dim]
    fake_cat = np.round(fake_static_np[:, num_dim:num_dim + cat_dim]).astype(np.int32)

    real_num_inv, real_seq_inv, fake_num_inv, fake_seq_inv = inverse_transform_all(
        real_num, real_seq, fake_num, fake_seq, preprocessor, config
    )
    evaluate_and_log_all(
        real_num_inv, real_cat, real_seq_inv, real_mask,
        fake_num_inv, fake_cat, fake_seq_inv,
        display_name, train_time, gen_time, config
    )

if __name__ == "__main__":
    set_seed(42)

    print("=" * 70)
    print("🌟 start Baseline🌟")
    print(f"🎯 SDV Epochs = {getattr(config, 'epochs', 60)}, TabDDPM Iterations = 3000, Synthcity TS Iterations = 200")
    print("=" * 70)

    script_dir = Path(__file__).parent.parent
    input_path_table = os.path.join(script_dir, config.data_path_table)
    input_path_seq = os.path.join(script_dir, config.data_path_seq)

    data_df_table = pd.read_csv(input_path_table).dropna()
    data_df_seq = pd.read_csv(input_path_seq).dropna()

    preprocessor = HybridDataPreprocessor()
    table_num, table_cat, seq_feats, seq_masks, _, _, _, _ = preprocessor.fit_transform(
        data_df_table, data_df_seq,
        id_col=config.id_col, seq_col=config.seq_col, seq_columns=config.seq_columns
    )

    table_num = table_num.astype(np.float32)
    seq_feats = seq_feats.astype(np.float32)
    if seq_masks is not None:
        seq_masks = seq_masks.astype(np.float32)

    print(
        f"✅ preprocess complete：sample = {table_num.shape[0]}, num shape = {table_num.shape[1]}, cat shape = {table_cat.shape[1]}, temporal shape = {seq_feats.shape[1:]}\n")

    # 1.CTGAN, TVAE
    run_sdv_baseline("CTGAN", table_num, table_cat, seq_feats, seq_masks, config, preprocessor)
    run_sdv_baseline("TVAE", table_num, table_cat, seq_feats, seq_masks, config, preprocessor)

    # 2.TabDDPM
    run_tabddpm_baseline(table_num, table_cat, seq_feats, seq_masks, config, preprocessor)

    # 3. TimeGAN, FourierFlows, TimeVAE
    run_synthcity_ts_baseline("timegan", table_num, table_cat, seq_feats, seq_masks, config, preprocessor)
    run_synthcity_ts_baseline("fflows", table_num, table_cat, seq_feats, seq_masks, config, preprocessor)
    run_synthcity_ts_baseline("timevae", table_num, table_cat, seq_feats, seq_masks, config, preprocessor)

    print("\n" + "=" * 70)
    print("🎉🎉🎉  All Baseline Evaluation complete")
    print("=" * 70)
