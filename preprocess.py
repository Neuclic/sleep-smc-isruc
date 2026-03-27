import os
import numpy as np
import mne
import glob

# ================= 配置 =================
DATA_RAW_DIR = r"D:\SleepProject\data_raw"
OUTPUT_DIR = r"D:\SleepProject\data_processed"
# =======================================

def read_isruc_subject(rec_path, txt_path):
    """
    读取 ISRUC 数据。
    自动修复: 如果是 .rec 后缀，自动重命名为 .edf 以满足 MNE 库的要求。
    """
    # --- 关键修复开始 ---
    if rec_path.endswith(".rec"):
        edf_path = rec_path[:-4] + ".edf" # 把 .rec 换成 .edf
        try:
            if not os.path.exists(edf_path):
                os.rename(rec_path, edf_path)
                print(f"   [自动修复] 已将文件后缀从 .rec 改为 .edf")
            rec_path = edf_path
        except Exception as e:
            print(f"   [警告] 重命名失败: {e}，尝试直接读取...")
    # --- 关键修复结束 ---

    # 1. 读取 EEG 信号
    # preload=True 将数据加载进内存
    # stimulus_channel=None 防止 MNE 自动找刺激通道报错
    try:
        raw = mne.io.read_raw_edf(rec_path, preload=True, verbose=False, stimulus_channel=None)
    except TypeError:
         # 旧版本 mne 兼容
         raw = mne.io.read_raw_edf(rec_path, preload=True, verbose=False)

    # ISRUC 通道通常包含: C3-A2, C4-A1, LOC-A2, ROC-A1, X1, X2...
    # 我们这里选取常用的几个通道，或者你根据论文需求修改
    # 这里简单起见，我们尝试选取包含 'C3', 'C4', 'O1', 'O2' 等字眼的通道
    # 为了保证代码通用，这里暂时只保留所有 EEG/EOG 通道，后续再筛选
    
    # 重新采样到 100Hz (标准操作)
    if raw.info['sfreq'] != 100:
        raw.resample(100, npad="auto")

    # 2. 读取标签 (TXT)
    # 标签文件每行是一个数字 (1-5 或 0-4)，代表每 30秒 的睡眠阶段
    with open(txt_path, 'r') as f:
        labels = [int(line.strip()) for line in f.readlines() if line.strip().isdigit()]
    
    return raw, labels

def extract_epochs(raw, labels):
    """
    将连续信号切割成 30秒 的片段 (Epochs)
    """
    data = raw.get_data() # shape: (n_channels, n_times)
    sfreq = raw.info['sfreq'] # 应该是 100
    epoch_len = 30 * int(sfreq) # 30秒 * 100Hz = 3000点
    
    n_epochs = len(labels)
    n_channels = data.shape[0]
    
    # 截取数据以匹配标签数量
    # 有时候信号比标签长，有时候标签比信号长，取交集
    max_samples = n_epochs * epoch_len
    if data.shape[1] < max_samples:
        # 如果信号不够长，就减少标签数量
        n_epochs = data.shape[1] // epoch_len
        labels = labels[:n_epochs]
        max_samples = n_epochs * epoch_len
    
    data = data[:, :max_samples]
    
    # 重塑数组: (n_epochs, n_channels, epoch_len)
    # 先转置方便切分，或者直接 reshape
    # data: (ch, epochs * len) -> (ch, epochs, len) -> (epochs, ch, len)
    data = data.reshape(n_channels, n_epochs, epoch_len)
    data = data.transpose(1, 0, 2)
    
    return data, np.array(labels)

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print(f"源数据目录: {DATA_RAW_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")

    # 遍历 subject1 到 subject10
    # 注意：之前的代码可能生成了 .rec，这里我们会动态处理
    for i in range(1, 11):
        # 优先找 .rec，如果已经被改名成 .edf 了就找 .edf
        rec_name = f"subject{i}.rec"
        edf_name = f"subject{i}.edf"
        txt_name = f"subject{i}.txt"
        
        rec_path = os.path.join(DATA_RAW_DIR, rec_name)
        edf_path = os.path.join(DATA_RAW_DIR, edf_name)
        txt_path = os.path.join(DATA_RAW_DIR, txt_name)
        
        # 确定使用哪个文件路径
        target_path = None
        if os.path.exists(rec_path):
            target_path = rec_path
        elif os.path.exists(edf_path):
            target_path = edf_path
            
        if target_path and os.path.exists(txt_path):
            print(f"\n正在处理: subject{i} ...")
            try:
                raw, labels = read_isruc_subject(target_path, txt_path)
                
                # 切片
                X, y = extract_epochs(raw, labels)
                print(f"   提取数据形状: {X.shape}") # (epochs, channels, 3000)
                print(f"   标签数量: {len(y)}")
                
                # 保存为 .npz 文件 (numpy压缩格式，读取很快)
                save_path = os.path.join(OUTPUT_DIR, f"subject{i}.npz")
                np.savez(save_path, x=X, y=y, fs=100.0, ch_names=raw.ch_names)
                print(f"   ✅ 已保存到: {save_path}")
                
            except Exception as e:
                print(f"   ❌ 处理 subject{i} 时出错: {e}")
                # 打印详细错误方便调试
                import traceback
                traceback.print_exc()
        else:
            print(f"⚠️ 跳过 subject{i}: 文件不完整 (找不到 {rec_name}/{edf_name} 或 {txt_name})")

    print("\n====== 预处理结束 ======")

if __name__ == "__main__":
    main()

