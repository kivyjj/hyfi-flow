# config.py
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class Config:
    latent_dim: int = 256
    cond_dim: int = 128
    max_seq_len: int = 116

    # 网络结构
    d_model: int = 256
    hidden_dim: int = 512
    num_heads: int = 8
    dropout: float = 0.1
    num_blocks: int = 8

    # 训练参数
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    guidance_scale: float = 2.0
    epochs: int = 60

    # 流匹配参数
    num_ode_steps: int = 50
    min_signal_rate: float = 0.02
    max_signal_rate: float = 0.95
    cfg_scale: float = 1.5

    # 生成参数
    num_samples: int = 1000
    temperature: float = 1.0

    # Fannie Mae 列配置
    # id_col: str = 'Loan_Identifier'
    # num_columns = ['Orig_Interest_Rate', 'Orig_UPB', 'Orig_Loan_Term', 'Orig_LTV', 'Num_Borrowers', 'DTI', 'Borrower_Credit_Score_Orig']
    # cat_columns = ['Channel', 'Servicer_Name', 'First_Time_Home_Buyer_Ind', 'Loan_Purpose', 'Property_Type', 'Property_State', 'Amortization_Type', 'Curr_Loan_Delinq_Status']
    # seq_col: str = 'Monthly_Rpt_Prd'
    # seq_columns = ['Total_Principal_Curr']
    # table_dim: int = 15
    # table_num_dim: int = 7
    # table_cat_dim: int = 8
    # seq_dim: int = 1
    # seq_len: int = 9
    # is_categorical_target = False
    # target_col_idx = 1

    # # HOME CREDIT 列配置
    id_col: str = 'SK_ID_CURR'
    num_columns = [
        'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3',
        'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY',
        'DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_ID_PUBLISH'
    ]
    cat_columns = [
        'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
        'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS'
    ]
    seq_col: str = 'MONTHS_BALANCE'
    seq_columns = [
        'AMT_BALANCE', 'AMT_CREDIT_LIMIT_ACTUAL', 'AMT_DRAWINGS_ATM_CURRENT',
        'AMT_DRAWINGS_CURRENT', 'AMT_PAYMENT_TOTAL_CURRENT', 'CNT_DRAWINGS_CURRENT',
        'SK_DPD'
    ]
    target_col: str = 'TARGET'
    table_dim: int = 15
    table_num_dim: int = 9
    table_cat_dim: int = 6
    seq_dim: int = 7
    seq_len: int = 24
    max_seq_len = 24
    is_categorical_target = True
    target_col_idx = 1

    # private data 列配置
    # id_col: str = 'GRZH'
    # num_columns = ['AGE', 'JTYSR', 'DKYE', 'DKQS', 'FWJZMJ', 'FWZJ', 'GFSFK', 'GRJCBL', 'GRJCJS', 'GRZHYE', 'DWJCRS',
    #                'DWFCRS']
    # cat_columns = ['XINGBIE', 'FWZL', 'FWXZ', 'DWLSGX', 'DWJJLX', 'DWSSHY', 'DKZT']
    # seq_col: str = 'JZRQ'
    # seq_columns = ['FSE', 'GRZHYE']
    # max_seq_len: int = 116
    # table_dim: int = 18
    # table_num_dim: int = 12
    # table_cat_dim: int = 6
    # seq_dim: int = 2
    # seq_len: int = 116
    # is_categorical_target = True
    # target_col_idx = 6

    # 保存地址
    save_dir: str = 'dataset/output'

    # 数据路径
    # data_path_table: str = "dataset/input/fannie_mae_tabular.csv"
    # data_path_seq: str = "dataset/input/fannie_mae_sequence.csv"
    data_path_table = "./dataset/input/home_credit_tabular.csv"
    data_path_seq = "./dataset/input/home_credit_sequence.csv"
    # data_path_table: str = "dataset/input/static.csv"
    # data_path_seq: str = "dataset/input/tempo.csv"
    FANNIE_MAE_INPUT: str = "/Users/xuyayun/PycharmProjects/finflow/dataset/Fannie Mae/merged.csv"
    FANNIE_MAE_OUTPUT: str = "/Users/xuyayun/PycharmProjects/finflow/dataset/Fannie Mae/Q3.csv"
    FANNIE_MAE_TABULAR_OUT: str = "/Users/xuyayun/PycharmProjects/finflow/dataset/Fannie Mae/fannie_mae_tabular.csv"
    FANNIE_MAE_SEQUENCE_OUT: str = "/Users/xuyayun/PycharmProjects/finflow/dataset/Fannie Mae/fannie_mae_sequence.csv"
    FANNIE_MAE_SAMPLE_SIZE: Optional[int] = 50000
    wandb_csv_path: str = "//dataset/input/wandb/"

    def to_dict(self):
        """转换为可序列化的字典"""
        return asdict(self)


# 创建全局配置实例
config = Config()
