import pandas as pd
import os

# ==========================================
# 1. 准备数据 (基于你的最终结果)
# ==========================================

# 表1：总体性能指标 (Mean ± Std)
# 我们把 Mean 和 Std 分开列，方便画误差棒图
summary_data = {
    "Modality": ["Multimodal (Proposed)", "EEG Only", "EOG Only", "EMG Only"],
    "Accuracy": [0.7362, 0.7216, 0.6937, 0.3527],
    "Accuracy_Std": [0.0468, 0.0549, 0.0420, 0.0300],
    "Macro_F1": [0.7086, 0.6960, 0.6556, 0.3189],
    "Macro_F1_Std": [0.0333, 0.0459, 0.0532, 0.0267],
    "Kappa": [0.6572, 0.6417, 0.6028, 0.1700],
    "Kappa_Std": [0.0592, 0.0689, 0.0524, 0.0404]
}

# 表2：分具体类别的 F1 Score (Per-class F1)
# 这是展示你模型 REM 识别优势的关键数据
class_data = {
    "Class": ["Wake", "N1", "N2", "N3", "REM"],
    "Multimodal": [0.8307, 0.4344, 0.7246, 0.8104, 0.7428],
    "EEG_Only":   [0.7972, 0.4636, 0.6932, 0.8278, 0.6983],
    "EOG_Only":   [0.8271, 0.4109, 0.6934, 0.7588, 0.5879],
    "EMG_Only":   [0.4113, 0.1411, 0.2918, 0.3363, 0.4142]
}

# 创建 DataFrame
df_summary = pd.DataFrame(summary_data)
df_class = pd.DataFrame(class_data)

# 计算 REM 提升百分比 (作为报告亮点)
rem_improvement = (df_class.loc[4, "Multimodal"] - df_class.loc[4, "EEG_Only"]) / df_class.loc[4, "EEG_Only"] * 100
print(f"Calculated REM Improvement: {rem_improvement:.2f}%")

# ==========================================
# 2. 导出到 Excel 并美化
# ==========================================
output_file = "SleepSMC_Final_Results.xlsx"

# 使用 xlsxwriter 引擎以支持更丰富的格式
with pd.ExcelWriter(output_file, engine='xlsxwriter') as writer:
    
    # --- 写入 Sheet 1: Overall Performance ---
    df_summary.to_excel(writer, sheet_name='Overall Performance', index=False, startrow=1)
    
    workbook = writer.book
    worksheet1 = writer.sheets['Overall Performance']
    
    # 定义格式
    header_fmt = workbook.add_format({'bold': True, 'text_wrap': True, 'valign': 'top', 'fg_color': '#D7E4BC', 'border': 1})
    num_fmt = workbook.add_format({'num_format': '0.0000', 'border': 1})
    highlight_fmt = workbook.add_format({'bold': True, 'font_color': 'red', 'num_format': '0.0000', 'bg_color': '#FFFF00', 'border': 1})
    
    # 设置列宽
    worksheet1.set_column('A:A', 25) # Modality
    worksheet1.set_column('B:G', 15) # Metrics
    
    # 写入标题
    worksheet1.write(0, 0, "Table 1: Cross-Validation Average Results (Mean ± Std)", workbook.add_format({'bold': True, 'font_size': 12}))
    
    # 应用数据格式
    for row_idx in range(len(df_summary)):
        for col_idx in range(len(df_summary.columns)):
            # 如果是 Multimodal 的 Accuracy 或 Kappa，高亮显示
            val = df_summary.iloc[row_idx, col_idx]
            if isinstance(val, float):
                if row_idx == 0 and col_idx in [1, 3, 5]: # Multimodal 的 Acc, F1, Kappa
                    worksheet1.write(row_idx + 2, col_idx, val, highlight_fmt)
                else:
                    worksheet1.write(row_idx + 2, col_idx, val, num_fmt)

    # --- 写入 Sheet 2: Per-Class Analysis ---
    df_class.to_excel(writer, sheet_name='Per-Class Analysis', index=False, startrow=1)
    worksheet2 = writer.sheets['Per-Class Analysis']
    
    # 设置列宽
    worksheet2.set_column('A:A', 10)
    worksheet2.set_column('B:E', 15)
    
    # 写入标题
    worksheet2.write(0, 0, "Table 2: F1-Score Comparison per Sleep Stage", workbook.add_format({'bold': True, 'font_size': 12}))
    
    # 应用数据格式
    for row_idx in range(len(df_class)):
        for col_idx in range(len(df_class.columns)):
            val = df_class.iloc[row_idx, col_idx]
            if isinstance(val, float):
                # 高亮 REM 期的 Multimodal 结果
                if row_idx == 4 and col_idx == 1: # REM row, Multimodal col
                     worksheet2.write(row_idx + 2, col_idx, val, highlight_fmt)
                else:
                    worksheet2.write(row_idx + 2, col_idx, val, num_fmt)
            else:
                 worksheet2.write(row_idx + 2, col_idx, val, workbook.add_format({'bold': True, 'border': 1}))

print(f"Excel file created successfully: {os.path.abspath(output_file)}")
print("你可以直接把这个 Excel 发给导师，或者复制里面的数据画图。")
