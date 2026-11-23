import numpy as np
import warnings
from sklearn.metrics import pairwise_distances
import logging
from sdmetrics.reports.single_table import QualityReport
from sdv.metadata import Metadata
import pandas as pd
from config import config
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.neighbors import NearestNeighbors


def evaluate_generation_metrics(real_num, real_cat, real_seq, real_seq_padding_mask,
                                fake_num, fake_cat, fake_seq):

    print("\n--- 🚀 Universal Evaluation ---")

    batch_size, seq_len, seq_feats = fake_seq.shape
    # ========================================================
    # 0. preprocess
    # ========================================================
    if real_seq_padding_mask is not None:
        pad_mask_np = np.expand_dims(real_seq_padding_mask, axis=-1)
        real_seq_valid = real_seq * pad_mask_np
        if fake_seq.shape[0] < pad_mask_np.shape[0]:
            pad_mask_np = pad_mask_np[:fake_seq.shape[0]]
        fake_seq_valid = fake_seq * pad_mask_np
    else:
        real_seq_valid = real_seq
        fake_seq_valid = fake_seq

    real_seq_nan = real_seq_valid.copy()
    fake_seq_nan = fake_seq_valid.copy()

    if real_seq_padding_mask is not None:
        pad_mask_bool = np.expand_dims((real_seq_padding_mask == 0.0), axis=-1)
        real_seq_nan = np.where(pad_mask_bool, np.nan, real_seq_nan)
        if fake_seq.shape[0] < pad_mask_bool.shape[0]:
            pad_mask_bool = pad_mask_bool[:fake_seq.shape[0]]
        fake_seq_nan = np.where(pad_mask_bool, np.nan, fake_seq_nan)

    # ========================================================
    # 1. Tabular TVD, SDMetrics, Seq ACF
    # ========================================================
    print(">> 1. TVD, ACF...")

    # 1.A Tabular Categorical (Total Variation Distance)
    tab_cat_tvd = []
    for col in range(real_cat.shape[1]):
        real_vals = real_cat[:, col].astype(int)
        fake_vals = fake_cat[:, col].astype(int)
        max_val = max(np.max(real_vals), np.max(fake_vals))

        real_dist = np.bincount(real_vals, minlength=max_val + 1) / len(real_vals)
        fake_dist = np.bincount(fake_vals, minlength=max_val + 1) / len(fake_vals)
        tvd = 0.5 * np.sum(np.abs(real_dist - fake_dist))
        tab_cat_tvd.append(tvd)
    tab_cat_fidelity = np.mean(tab_cat_tvd) if tab_cat_tvd else 1.0

    # 1.B SDMETRICS (Tabular Only)
    print(">> 1.B SDMetrics (Tabular Only)...")
    num_dim = real_num.shape[1]
    cat_dim = real_cat.shape[1]
    col_names = [f"num_{i}" for i in range(num_dim)] + [f"cat_{i}" for i in range(cat_dim)]

    df_real_tab = pd.DataFrame(np.hstack([real_num, real_cat]), columns=col_names)
    df_gen_tab = pd.DataFrame(np.hstack([fake_num, fake_cat]), columns=col_names)

    for i in range(cat_dim):
        df_real_tab[f"cat_{i}"] = df_real_tab[f"cat_{i}"].astype(int).astype(str)
        df_gen_tab[f"cat_{i}"] = df_gen_tab[f"cat_{i}"].astype(int).astype(str)

    metadata = Metadata()
    metadata.add_table(table_name='tabular_only')
    for col in col_names:
        if col.startswith('cat_') or col in config.cat_columns:
            metadata.add_column(table_name='tabular_only', column_name=col, sdtype='categorical')
        else:
            metadata.add_column(table_name='tabular_only', column_name=col, sdtype='numerical',
                                computer_representation='Float')
    meta_dict = metadata.to_dict()['tables']['tabular_only']

    sdv_shape_score, sdv_trend_score = 0.0, 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.getLogger("sdmetrics").setLevel(logging.ERROR)
        report = QualityReport()
        report.generate(df_real_tab, df_gen_tab, meta_dict, verbose=False)
        details = report.get_properties()
        if not details.empty:
            sdv_shape_score = details[details['Property'] == 'Column Shapes']['Score'].iloc[0]
            sdv_trend_score = details[details['Property'] == 'Column Pair Trends']['Score'].iloc[0]

    # 1.C Sequence Autocorrelation Error (ACF-MAE)
    print(">> 1.C ACF...")

    def compute_acf(seq, max_lag=5):
        acfs = []
        for lag in range(1, max_lag + 1):
            seq_t = seq[:, lag:]
            seq_t_minus_lag = seq[:, :-lag]
            for i in range(seq.shape[0]):
                valid_t = seq_t[i][~np.isnan(seq_t[i])]
                valid_t_lag = seq_t_minus_lag[i][~np.isnan(seq_t_minus_lag[i])]
                min_len = min(len(valid_t), len(valid_t_lag))
                if min_len > 2:
                    std_t = np.std(valid_t[:min_len])
                    std_lag = np.std(valid_t_lag[:min_len])
                    if std_t > 1e-6 and std_lag > 1e-6:  # 防除 0 崩溃
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", category=RuntimeWarning)
                            corr = np.corrcoef(valid_t[:min_len], valid_t_lag[:min_len])[0, 1]
                            if not np.isnan(corr):
                                acfs.append(corr)
        return np.mean(acfs) if acfs else 0.0

    acf_errors = []
    for feat_idx in range(seq_feats):
        real_feat_nan = real_seq_nan[:, :, feat_idx]
        fake_feat_nan = fake_seq_nan[:, :, feat_idx]

        real_acf = compute_acf(real_feat_nan)
        fake_acf = compute_acf(fake_feat_nan)
        feat_name = config.seq_columns[feat_idx] if feat_idx < len(config.seq_columns) else f"feat_{feat_idx}"
        print(
            f"   [ACF Breakdown] {feat_name:<10} | Real ACF: {real_acf:.4f} | Fake ACF: {fake_acf:.4f} | MAE: {abs(real_acf - fake_acf):.4f}")
        acf_errors.append(np.abs(real_acf - fake_acf))

    seq_acf_mae = np.mean(acf_errors) if acf_errors else 1.0

    # ========================================================
    # evaluation 2: CMCD
    # ========================================================
    print(">> 2. CMCD...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        real_seq_mean = np.nanmean(real_seq_nan, axis=1)
        real_seq_std = np.nanstd(real_seq_nan, axis=1)
        real_seq_max = np.nanmax(real_seq_nan, axis=1)

        fake_seq_mean = np.nanmean(fake_seq_nan, axis=1)
        fake_seq_std = np.nanstd(fake_seq_nan, axis=1)
        fake_seq_max = np.nanmax(fake_seq_nan, axis=1)

    real_seq_features = np.nan_to_num(np.hstack([real_seq_mean, real_seq_std, real_seq_max]), nan=0.0)
    fake_seq_features = np.nan_to_num(np.hstack([fake_seq_mean, fake_seq_std, fake_seq_max]), nan=0.0)

    enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    enc.fit(real_cat)
    real_cat_onehot = enc.transform(real_cat)
    fake_cat_onehot = enc.transform(fake_cat)

    real_tab = np.hstack([real_num, real_cat_onehot])
    fake_tab = np.hstack([fake_num, fake_cat_onehot])

    sample_size = min(2000, real_tab.shape[0], fake_tab.shape[0])

    idx_real = np.random.choice(real_tab.shape[0], sample_size, replace=False)
    sample_real_tab = real_tab[idx_real]
    sample_real_seq = real_seq_features[idx_real]

    idx_fake = np.random.choice(fake_tab.shape[0], sample_size, replace=False)
    sample_fake_tab = fake_tab[idx_fake]
    sample_fake_seq = fake_seq_features[idx_fake]

    # HSIC
    real_hsic = compute_hsic(sample_real_tab, sample_real_seq)

    # HSIC
    fake_hsic = compute_hsic(sample_fake_tab, sample_fake_seq)

    # Cross-Modal HSIC Difference (CMHD)
    diff = np.abs(real_hsic - fake_hsic)/(real_hsic + fake_hsic + 1e-8)
    ratio = fake_hsic / (real_hsic + 1e-8)
    strenth_penalty = max(0.0, 0.5 - ratio)
    cross_modal_corr_diff = diff + 0.5 * strenth_penalty

    # ========================================================
    # 3: JDDR
    # ========================================================
    print(">> 3. Joint Diversity Ratio...")
    sample_limit = 5000
    real_n_samples = real_seq_valid.shape[0]
    fake_n_samples = fake_seq_valid.shape[0]
    real_idx = np.random.choice(
        real_n_samples, min(sample_limit, real_n_samples), replace=False
    )
    fake_idx = np.random.choice(
        fake_n_samples, min(sample_limit, fake_n_samples), replace=False
    )
    sample_real_tab = real_tab[real_idx]
    sample_fake_tab = fake_tab[fake_idx]
    sample_real_seq = real_seq_valid[real_idx].reshape(len(real_idx), -1)
    sample_fake_seq = fake_seq_valid[fake_idx].reshape(len(fake_idx), -1)

    sample_real_joint = np.hstack([sample_real_tab, sample_real_seq])
    sample_fake_joint = np.hstack([sample_fake_tab, sample_fake_seq])

    dist_real = pairwise_distances(sample_real_joint, metric='euclidean')
    mean_real_div = np.mean(dist_real[np.triu_indices_from(dist_real, k=1)])

    dist_fake = pairwise_distances(sample_fake_joint, metric='euclidean')
    mean_fake_div = np.mean(dist_fake[np.triu_indices_from(dist_fake, k=1)])

    joint_div_ratio = mean_fake_div / mean_real_div if mean_real_div > 0 else 0.0

    # ========================================================
    # 4: Privacy Evaluation (DCR & NNDR)
    # ========================================================
    print(">> 4. DCR, NNDR...")

    real_joint = np.hstack([
        real_tab,
        real_seq_valid.reshape(real_seq_valid.shape[0], -1)
    ])

    fake_joint = np.hstack([
        fake_tab,
        fake_seq_valid.reshape(fake_seq_valid.shape[0], -1)
    ])

    scaler = StandardScaler()

    real_joint_scaled = scaler.fit_transform(real_joint)
    fake_joint_scaled = scaler.transform(fake_joint)

    privacy_metrics = compute_dcr_nndr(
        real_joint_scaled,
        fake_joint_scaled
    )

    print("\n--- [Evaluation Complete] ---")
    print(f"\n--- [dcr] --- {privacy_metrics['mean_dcr']} {privacy_metrics['median_dcr']} ")
    print(f"\n--- [nndr] --- {privacy_metrics['mean_nndr']} {privacy_metrics['median_nndr']} ")
    return {
        'tab_cat_tvd': tab_cat_fidelity,
        'sdv_shape_score': sdv_shape_score,
        'sdv_trend_score': sdv_trend_score,
        'seq_acf_mae': seq_acf_mae,
        'cross_modal_corr_diff': cross_modal_corr_diff,
        'joint_div_ratio': joint_div_ratio,
        'mean_dcr': privacy_metrics['mean_dcr'],
        'mean_nndr': privacy_metrics['mean_nndr'],
        'median_dcr': privacy_metrics['median_dcr'],
        'median_nndr': privacy_metrics['median_nndr']
    }

def compute_hsic(X, Y):

    X_scaled = StandardScaler().fit_transform(X)
    Y_scaled = StandardScaler().fit_transform(Y)

    n = X_scaled.shape[0]

    gamma_x = 1.0 / X_scaled.shape[1] if X_scaled.shape[1] > 0 else 1.0
    gamma_y = 1.0 / Y_scaled.shape[1] if Y_scaled.shape[1] > 0 else 1.0

    K = rbf_kernel(X_scaled, gamma=gamma_x)
    L = rbf_kernel(Y_scaled, gamma=gamma_y)

    H = np.eye(n) - np.ones((n, n)) / n

    K_c = H @ K @ H
    L_c = H @ L @ H

    hsic_val = np.sum(K_c * L_c) / ((n - 1) ** 2)
    return hsic_val
from sklearn.neighbors import NearestNeighbors

def compute_dcr_nndr(
        real_joint,
        fake_joint,
        batch_size=5000):

    real_joint = real_joint.astype(np.float32)
    fake_joint = fake_joint.astype(np.float32)

    nn_model = NearestNeighbors(
        n_neighbors=2,
        metric='euclidean',
        algorithm='auto',
        n_jobs=-1
    )

    nn_model.fit(real_joint)

    d1_list = []
    d2_list = []

    for i in range(0, len(fake_joint), batch_size):

        batch = fake_joint[i:i+batch_size]

        distances, _ = nn_model.kneighbors(
            batch,
            n_neighbors=2,
            return_distance=True
        )

        d1_list.append(distances[:, 0])
        d2_list.append(distances[:, 1])

    d1 = np.concatenate(d1_list)
    d2 = np.concatenate(d2_list)

    nndr = d1 / (d2 + 1e-8)

    return {
        'mean_dcr': float(np.mean(d1)),
        'median_dcr': float(np.median(d1)),
        'min_dcr': float(np.min(d1)),
        'mean_nndr': float(np.mean(nndr)),
        'median_nndr': float(np.median(nndr)),
        'max_nndr': float(np.max(nndr)),
    }
