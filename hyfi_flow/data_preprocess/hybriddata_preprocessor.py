import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pandas as pd
from typing import List
from config import config
from pathlib import Path

class HybridDataPreprocessor:
    def __init__(self):
        self.table_scalers = {}
        self.cat_encoders = {}
        self.seq_scalers = {}
        self.feature_info = {}

    def fit_transform(self, df_table: pd.DataFrame = None, df_seq: pd.DataFrame = None, id_col: str = 'GRZH', seq_col: str= 'JZRQ', seq_columns: List[str] = None):

        table_ids = set(df_table[id_col].unique())
        seq_ids = set(df_seq[id_col].unique())
        common_ids = sorted(list(table_ids & seq_ids))
        df_table_filtered = df_table[df_table[id_col].isin(common_ids)].copy()
        df_seq_filtered = df_seq[df_seq[id_col].isin(common_ids)].copy()
        df_table_filtered = df_table_filtered.sort_values(id_col).reset_index(drop=True)
        id_to_index = {id: idx for idx, id in enumerate(common_ids)}
        # 1. treat tabular data, including numerical and categorical
        if df_table_filtered is not None:
            table_numerical, table_categorical, cat_cardinalities = self.fit_transform_tabular_data(df_table_filtered, id_col)
        # 2. treat sequence data
        if df_seq_filtered is not None:
            seq_features, seq_padding_masks = self.fit_transform_seq_data(common_ids, df_seq_filtered, id_col, id_to_index, seq_col, seq_columns)
        return table_numerical, table_categorical, seq_features, seq_padding_masks, cat_cardinalities, self.cat_encoders, self.table_scalers, self.seq_scalers

    def fit_transform_seq_data(self, common_ids, df_seq_filtered, id_col, id_to_index, seq_col, seq_columns):
        for col in seq_columns:
            scaler = StandardScaler()
            # 获取该特征在整个数据集里的所有有效值进行全局拟合
            all_valid_vals = df_seq_filtered[col].dropna().values.reshape(-1, 1)
            if len(all_valid_vals) > 0:
                scaler.fit(all_valid_vals)
            self.seq_scalers[col] = scaler
        groups = df_seq_filtered.groupby(id_col)
        max_seq_len = groups.size().max()
        num_seq_features = len(seq_columns)
        seq_features = np.zeros((len(common_ids), max_seq_len, num_seq_features))
        seq_padding_masks = np.zeros((len(common_ids), max_seq_len))

        for id, group in groups:
            if id not in id_to_index:
                continue
            idx = id_to_index[id]
            group = group.sort_values(seq_col)
            seq_len = min(len(group), max_seq_len)
            seq_padding_masks[idx, :seq_len] = 1.0

            for f, col in enumerate(seq_columns):
                raw_values = group[col].values[:seq_len]
                clean_values = np.nan_to_num(raw_values, nan=0.0)
                scaled = self.seq_scalers[col].transform(clean_values.reshape(-1, 1)).flatten()
                seq_features[idx, :seq_len, f] = scaled

        return seq_features, seq_padding_masks

    def fit_transform_tabular_data(self, df_table_filtered, id_col):
        cat_cardinalities = []
        num_features_list = []
        cat_features_list = []

        for col in config.num_columns:
            if col == id_col:
                continue
            vals = df_table_filtered[col].fillna(0).values.reshape(-1, 1)

            scaler = StandardScaler()
            scaled = scaler.fit_transform(vals)

            num_features_list.append(scaled)
            self.table_scalers[col] = scaler
            self.feature_info[f'table_num_{col}'] = 'numerical'

        for col in config.cat_columns:
            temp_series = df_table_filtered[col].fillna("Unknown").astype(str)

            encoder = LabelEncoder()
            encoded = encoder.fit_transform(temp_series)

            cat_features_list.append(encoded.reshape(-1, 1))
            self.cat_encoders[col] = encoder
            cat_cardinalities.append(len(encoder.classes_))
            self.feature_info[f'table_num_{col}'] = 'categorical'

        table_numerical = np.hstack(num_features_list) if num_features_list else np.array([])
        table_categorical = np.hstack(cat_features_list) if cat_features_list else np.array([])

        return table_numerical, table_categorical, cat_cardinalities

def preprocess_fmdata():
    INPUT_FILE = config.FANNIE_MAE_INPUT
    input_path = Path(INPUT_FILE).resolve()
    OUTPUT = config.FANNIE_MAE_OUTPUT

    print(f"reading file: {input_path}")

    column_names = [
        "Reference_Pool_ID",
        "Loan_Identifier",
        "Monthly_Rpt_Prd",
        "Channel",
        "Seller_Name",
        "Servicer_Name",
        "Master_Servicer",
        "Orig_Interest_Rate",
        "Curr_Interest_Rate",
        "Orig_UPB",
        "UPB_at_Issuance",
        "Curr_Actual_UPB",
        "Orig_Loan_Term",
        "Origination_Date",
        "First_Pmt_Date",
        "Loan_Age",
        "Rem_Months_Legal_Maturity",
        "Rem_Months_To_Maturity",
        "Maturity_Date",
        "Orig_LTV",
        "Orig_CLTV",
        "Num_Borrowers",
        "DTI",
        "Borrower_Credit_Score_Orig",
        "CoBorrower_Credit_Score_Orig",
        "First_Time_Home_Buyer_Ind",
        "Loan_Purpose",
        "Property_Type",
        "Num_Units",
        "Occupancy_Status",
        "Property_State",
        "MSA",
        "Zip_Code_Short",
        "Mortgage_Ins_Pct",
        "Amortization_Type",
        "Prepay_Penalty_Ind",
        "Interest_Only_Ind",
        "Interest_Only_First_Pmt_Date",
        "Months_to_Amortization",
        "Curr_Loan_Delinq_Status",
        "Loan_Pmt_History",
        "Modification_Flag",
        "MI_Cancellation_Ind",
        "Zero_Bal_Code",
        "Zero_Bal_Effective_Date",
        "UPB_at_Removal",
        "Repurchase_Date",
        "Scheduled_Principal_Curr",
        "Total_Principal_Curr",
        "Unscheduled_Principal_Curr",
        "Last_Paid_Inst_Date",
        "Foreclosure_Date",
        "Disposition_Date",
        "Foreclosure_Costs",
        "Prop_Preservation_Repair_Costs",
        "Asset_Recovery_Costs",
        "Misc_Holding_Exp_Credits",
        "Taxes_for_Holding_Property",
        "Net_Sales_Proceeds",
        "Credit_Enhancement_Proceeds",
        "Repurchase_Make_Whole_Proceeds",
        "Other_Foreclosure_Proceeds",
        "Mod_Related_Non_Int_Bearing_UPB",
        "Principal_Forgiveness_Amt",
        "Orig_List_Start_Date",
        "Orig_List_Price",
        "Curr_List_Start_Date",
        "Curr_List_Price",
        "Borrower_Credit_Score_Issuance",
        "CoBorrower_Credit_Score_Issuance",
        "Borrower_Credit_Score_Curr",
        "CoBorrower_Credit_Score_Curr",
        "Mortgage_Ins_Type",
        "Servicing_Activity_Ind",
        "Curr_Period_Mod_Loss_Amt",
        "Cum_Mod_Loss_Amt",
        "Curr_Period_Credit_Event_Net_Gain_Loss",
        "Cum_Credit_Event_Net_Gain_Loss",
        "Special_Eligibility_Program",
        "Foreclosure_Principal_Writeoff_Amt",
        "Relocation_Mortgage_Ind",
        "Zero_Bal_Code_Change_Date",
        "Loan_Holdback_Ind",
        "Loan_Holdback_Effective_Date",
        "Delinquent_Accrued_Interest",
        "Property_Valuation_Method",
        "High_Balance_Loan_Ind",
        "ARM_Init_Fixed_Rate_Period_LE5_Ind",
        "ARM_Product_Type",
        "Initial_Fixed_Rate_Period",
        "Interest_Rate_Adj_Freq",
        "Next_Interest_Rate_Adj_Date",
        "Next_Pmt_Change_Date",
        "Index",
        "ARM_Cap_Structure",
        "Init_Interest_Rate_Cap_Up_Pct",
        "Periodic_Interest_Rate_Cap_Up_Pct",
        "Lifetime_Interest_Rate_Cap_Up_Pct",
        "Mortgage_Margin",
        "ARM_Balloon_Ind",
        "ARM_Plan_Number",
        "Borrower_Assistance_Plan",
        "HLTV_Refi_Option_Ind",
        "Deal_Name",
        "Repurchase_Make_Whole_Proceeds_Flag",
        "Alt_Delinq_Resolution",
        "Alt_Delinq_Resolution_Count",
        "Total_Deferral_Amt",
        "Pmt_Deferral_Mod_Event_Ind",
        "Interest_Bearing_UPB"
    ]

    df = pd.read_csv(
        input_path,
        sep='|',
        skipinitialspace=True,
        names=column_names,
        header=None
    )

    print(f"original shape: {df.shape}")

    drop_columns = [
        "Reference_Pool_ID",
        "Seller_Name",
        "Master_Servicer",
        "Curr_Interest_Rate",
        "Origination_Date",
        "First_Pmt_Date",
        "Loan_Age",
        "Rem_Months_To_Maturity",
        "Maturity_Date",
        "Orig_CLTV",
        "Occupancy_Status",
        "MSA",
        "Zip_Code_Short",
        "Mortgage_Ins_Pct",
        "Prepay_Penalty_Ind",
        "Interest_Only_Ind",
        "Modification_Flag",
        "MI_Cancellation_Ind",
        "Zero_Bal_Code",
        "Zero_Bal_Effective_Date",
        "UPB_at_Issuance",
        "UPB_at_Removal",
        "Repurchase_Date",
        "Scheduled_Principal_Curr",
        "Unscheduled_Principal_Curr",
        "Last_Paid_Inst_Date",
        "Foreclosure_Date",
        "Disposition_Date",
        "Foreclosure_Costs",
        "Prop_Preservation_Repair_Costs",
        "Asset_Recovery_Costs",
        "Misc_Holding_Exp_Credits",
        "Taxes_for_Holding_Property",
        "Net_Sales_Proceeds",
        "Credit_Enhancement_Proceeds",
        "Repurchase_Make_Whole_Proceeds",
        "Other_Foreclosure_Proceeds",
        "Mod_Related_Non_Int_Bearing_UPB",
        "Principal_Forgiveness_Amt",
        "Orig_List_Start_Date",
        "Orig_List_Price",
        "Curr_List_Start_Date",
        "Curr_List_Price",
        "Borrower_Credit_Score_Issuance",
        "CoBorrower_Credit_Score_Issuance",
        "Borrower_Credit_Score_Curr",
        "CoBorrower_Credit_Score_Curr",
        "Servicing_Activity_Ind",
        "Curr_Period_Mod_Loss_Amt",
        "Cum_Mod_Loss_Amt",
        "Curr_Period_Credit_Event_Net_Gain_Loss",
        "Cum_Credit_Event_Net_Gain_Loss",
        "Special_Eligibility_Program",
        "Foreclosure_Principal_Writeoff_Amt",
        "Relocation_Mortgage_Ind",
        "Zero_Bal_Code_Change_Date",
        "Loan_Holdback_Ind",
        "Loan_Holdback_Effective_Date",
        "Property_Valuation_Method",
        "High_Balance_Loan_Ind",
        "ARM_Init_Fixed_Rate_Period_LE5_Ind",
        "ARM_Product_Type",
        "Initial_Fixed_Rate_Period",
        "Interest_Rate_Adj_Freq",
        "Next_Interest_Rate_Adj_Date",
        "Next_Pmt_Change_Date",
        "Index",
        "ARM_Cap_Structure",
        "Init_Interest_Rate_Cap_Up_Pct",
        "Periodic_Interest_Rate_Cap_Up_Pct",
        "Lifetime_Interest_Rate_Cap_Up_Pct",
        "Mortgage_Margin",
        "ARM_Balloon_Ind",
        "ARM_Plan_Number",
        "Borrower_Assistance_Plan",
        "HLTV_Refi_Option_Ind",
        "Deal_Name",
        "Repurchase_Make_Whole_Proceeds_Flag",
        "Alt_Delinq_Resolution",
        "Alt_Delinq_Resolution_Count",
        "Total_Deferral_Amt",
        "Pmt_Deferral_Mod_Event_Ind",
        "Interest_Only_First_Pmt_Date",
        "Months_to_Amortization",
        "CoBorrower_Credit_Score_Orig",
        "Num_Units",
        "Mortgage_Ins_Type",
        "Delinquent_Accrued_Interest",
        "Interest_Bearing_UPB",
        "Rem_Months_Legal_Maturity",
    ]
    df = df.drop(columns=drop_columns)
    df['Monthly_Rpt_Prd'] = pd.to_datetime(df['Monthly_Rpt_Prd'], format='%m%d%y')
    print(f"final file shape: {df.shape}")

    df.to_csv(OUTPUT, index=False)

    print(f"\n✅ save completion！")

def preprocess_fmdata_split():
    INPUT_FILE = config.FANNIE_MAE_INPUT
    input_path = Path(INPUT_FILE).resolve()
    TABULAR_OUTPUT = config.FANNIE_MAE_TABULAR_OUT
    SEQUENCE_OUTPUT = config.FANNIE_MAE_SEQUENCE_OUT
    SAMPLE_SIZE = config.FANNIE_MAE_SAMPLE_SIZE

    print(f"reading file: {input_path}")

    df = pd.read_csv(input_path)
    print(f"original shape: {df.shape}")

    static_columns = [
        "Loan_Identifier",
        "Channel",
        "Servicer_Name",
        "Orig_Interest_Rate",
        "Orig_UPB",
        "Orig_Loan_Term",
        "Orig_LTV",
        "Num_Borrowers",
        "DTI",
        "Borrower_Credit_Score_Orig",
        "First_Time_Home_Buyer_Ind",
        "Loan_Purpose",
        "Property_Type",
        "Property_State",
        "Amortization_Type",
        "Curr_Loan_Delinq_Status"
    ]

    dynamic_columns = [
        "Monthly_Rpt_Prd",
        "Curr_Actual_UPB",
        # "Loan_Pmt_History",
        "Total_Principal_Curr"
    ]

    grouped = df.groupby("Loan_Identifier")

    tabular_list = []
    sequence_list = []

    for loan_id, group in grouped:
        static_row = group.iloc[0][static_columns].copy()  # get the first value for tabular data
        tabular_list.append(static_row)

        seq = group[dynamic_columns].copy()
        seq.insert(0, "Loan_Identifier", loan_id)
        sequence_list.append(seq)

    tabular_df = pd.DataFrame(tabular_list)
    sequence_df = pd.concat(sequence_list, ignore_index=True)

    if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(tabular_df):
        sampled_loan_ids = tabular_df["Loan_Identifier"].sample(n=SAMPLE_SIZE, random_state=42)
        tabular_df = tabular_df[tabular_df["Loan_Identifier"].isin(sampled_loan_ids)]
        sequence_df = sequence_df[sequence_df["Loan_Identifier"].isin(sampled_loan_ids)]

    print(f"Tabular: {tabular_df.shape} | Sequence: {sequence_df.shape}")

    # ====================== save as csv  ======================
    tabular_df.to_csv(TABULAR_OUTPUT, index=False)
    sequence_df.to_csv(SEQUENCE_OUTPUT, index=False)

    print(f"\n✅ save completion！")
    print(f"   Tabular  → {TABULAR_OUTPUT}")
    print(f"   Sequence → {SEQUENCE_OUTPUT}")

if __name__ == '__main__':
    # preprocess_fmdata()
    preprocess_fmdata_split()
