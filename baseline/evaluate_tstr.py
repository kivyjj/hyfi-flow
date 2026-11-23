import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, mean_squared_error, r2_score
import xgboost as xgb
import warnings
import gc
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")


def evaluate_ml_efficacy_tstr(real_num, real_cat, real_seq, real_mask,
                              fake_num, fake_cat, fake_seq,
                              target_col_idx, is_categorical_target=True):

    task_name = "Classification" if is_categorical_target else 'Regression'
    print("\n=======================================================")
    print(f"🚀 {task_name} task")
    print("  (TSTR: Train on Synthetic, Test on Real)")

    real_seq_nan = real_seq.copy()
    fake_seq_nan = fake_seq.copy()
    if real_mask is not None:
        pad_mask_bool = np.expand_dims((real_mask == 0.0), axis=-1)
        real_seq_nan = np.where(pad_mask_bool, np.nan, real_seq_nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        real_seq_mean = np.nan_to_num(np.nanmean(real_seq_nan, axis=1))
        real_seq_std = np.nan_to_num(np.nanstd(real_seq_nan, axis=1))

        fake_seq_mean = np.nan_to_num(np.nanmean(fake_seq_nan, axis=1))
        fake_seq_std = np.nan_to_num(np.nanstd(fake_seq_nan, axis=1))

    real_seq_feats = np.hstack([real_seq_mean, real_seq_std])
    fake_seq_feats = np.hstack([fake_seq_mean, fake_seq_std])

    if is_categorical_target:
        y_real = real_cat[:, target_col_idx].astype(int)
        y_fake = fake_cat[:, target_col_idx].astype(int)

        X_real_cat = np.delete(real_cat, target_col_idx, axis=1)
        X_fake_cat = np.delete(fake_cat, target_col_idx, axis=1)

        X_real = np.hstack([real_num, X_real_cat, real_seq_feats])
        X_fake = np.hstack([fake_num, X_fake_cat, fake_seq_feats])
    else:
        y_real = real_num[:, target_col_idx].astype(float)
        y_fake = fake_num[:, target_col_idx].astype(float)

        X_real_num = np.delete(real_num, target_col_idx, axis=1)
        X_fake_num = np.delete(fake_num, target_col_idx, axis=1)

        X_real = np.hstack([X_real_num, real_cat, real_seq_feats])
        X_fake = np.hstack([X_fake_num, fake_cat, fake_seq_feats])

    print("\n--- 正在排查导致 2 倍偏差的特征 ---")
    for i in range(X_real.shape[1]):
        r_m = X_real[:, i].mean()
        f_m = X_fake[:, i].mean()
        if abs(r_m) > 1e-5:
            ratio = f_m / r_m
            # 打印比例明显偏离 1.0 的特征（比如接近 0.5 或者接近 2.0）
            if abs(ratio - 1.0) > 0.3:
                print(f"💥 异常特征 [列索引 {i}]: 真实均值={r_m:.2f} | 生成均值={f_m:.2f} | 比值={ratio:.2f}")
    print("-----------------------------------\n")
    if is_categorical_target:
        X_real_train, X_real_test, y_real_train, y_real_test = train_test_split(
            X_real, y_real, test_size=0.2, random_state=42, stratify=y_real
        )
    else:
        X_real_train, X_real_test, y_real_train, y_real_test = train_test_split(
            X_real, y_real, test_size=0.2, random_state=42
        )

    xgb_params = {
        'random_state': 42,
        'n_jobs': 1,
        'tree_method': 'hist',
        'max_depth': 6
    }

    if is_categorical_target:
        unique_classes = np.unique(y_real)
        num_classes = len(unique_classes)
        xgb_params['objective'] = 'multi:softmax' if num_classes > 2 else 'binary:logistic'
        if num_classes > 2:
            xgb_params['num_class'] = num_classes
        xgb_params['eval_metric'] = 'mlogloss' if num_classes > 2 else 'logloss'
        ModelClass = xgb.XGBClassifier
    else:
        xgb_params['objective'] = 'reg:squarederror'
        xgb_params['eval_metric'] = 'rmse'
        ModelClass = xgb.XGBRegressor

    # ========================================================
    # 5. TRTR: Train on Real, Test on Real
    # ========================================================
    print(">> TRTR (Oracle Baseline)...")
    try:
        clf_real = ModelClass(**xgb_params)
        clf_real.fit(X_real_train, y_real_train)
        y_pred_real = clf_real.predict(X_real_test)

        if is_categorical_target:
            if len(y_pred_real.shape) > 1 and y_pred_real.shape[1] > 1:
                y_pred_real = np.argmax(y_pred_real, axis=1)
            trtr_score = f1_score(y_real_test, y_pred_real, average='macro')
            print(f"   [Oracle] TRTR F1-Score: {trtr_score:.4f}")
        else:
            mse_real = mean_squared_error(y_real_test, y_pred_real)
            trtr_score = r2_score(y_real_test, y_pred_real)
            print(f"   [Oracle] TRTR MSE: {mse_real:.4f} | R²: {trtr_score:.4f}")

    except Exception as e:
        print(f"⚠️ TRTR failed: {e}")
        trtr_score = 0.0001

    # ========================================================
    # 6. TSTR: Train on Synthetic, Test on Real
    # ========================================================
    print(">> TSTR (Your Synthetic Data)...")
    try:
        if is_categorical_target:
            le_fake = LabelEncoder()
            y_fake_encoded = le_fake.fit_transform(y_fake)
            num_classes_fake = len(le_fake.classes_)

            if num_classes_fake < 2:
                print("   ⚠️ Mode Collapse")
                y_pred_fake = np.full_like(y_real_test, le_fake.classes_[0])
                tstr_score = f1_score(y_real_test, y_pred_fake, average='macro')
                print(f"   [Ours/Baseline] TSTR F1-Score: {tstr_score:.4f}")
            else:
                xgb_params_fake = xgb_params.copy()
                xgb_params_fake['objective'] = 'multi:softmax' if num_classes_fake > 2 else 'binary:logistic'

                if num_classes_fake > 2:
                    xgb_params_fake['num_class'] = num_classes_fake
                elif 'num_class' in xgb_params_fake:
                    del xgb_params_fake['num_class']

                clf_fake = ModelClass(**xgb_params_fake)
                clf_fake.fit(X_fake, y_fake_encoded)

                y_pred_fake_encoded = clf_fake.predict(X_real_test)
                if len(y_pred_fake_encoded.shape) > 1 and y_pred_fake_encoded.shape[1] > 1:
                    y_pred_fake_encoded = np.argmax(y_pred_fake_encoded, axis=1)

                y_pred_fake = le_fake.inverse_transform(y_pred_fake_encoded)
                tstr_score = f1_score(y_real_test, y_pred_fake, average='macro')
                print(f"   [Ours/Baseline] TSTR F1-Score: {tstr_score:.4f}")
        else:
            clf_fake = ModelClass(**xgb_params)
            clf_fake.fit(X_fake, y_fake)
            y_pred_fake = clf_fake.predict(X_real_test)
            print(f"   [Debug] 真实测试集 y_real_test : 均值={y_real_test.mean():.1f}, 标准差={y_real_test.std():.1f}")
            print(f"   [Debug] 真实基准预测 y_pred_real: 均值={y_pred_real.mean():.1f}, 标准差={y_pred_real.std():.1f}")
            print(f"   [Debug] 合成数据预测 y_pred_fake: 均值={y_pred_fake.mean():.1f}, 标准差={y_pred_fake.std():.1f}")

            mse_fake = mean_squared_error(y_real_test, y_pred_fake)
            tstr_score = r2_score(y_real_test, y_pred_fake)
            print(f"   [Ours/Baseline] TSTR MSE: {mse_fake:.4f} | R²: {tstr_score:.4f}")

    except Exception as e:
        print(f"⚠️ TSTR failed: {e}")
        tstr_score = 0.0

    # ========================================================
    # 7. Utility Retention Rate
    # ========================================================
    trtr_eval = max(trtr_score, 0.0001)
    tstr_eval = max(tstr_score, 0.0)

    retention_rate = tstr_eval / trtr_eval

    metric_name = "F1-Score" if is_categorical_target else "R²"
    print(f"\n🏆 TSTR ({metric_name} Retention): {retention_rate * 100:.2f}%")
    print("=======================================================\n")

    try:
        del clf_real, clf_fake
        del X_real, X_fake, X_real_train, X_real_test
        del y_real, y_fake, y_real_train, y_real_test
    except Exception:
        pass
    gc.collect()

    return {
        'trtr_score': trtr_score,
        'tstr_score': tstr_score,
        'utility_retention': retention_rate
    }
