import os

class Config:
    # 数据路径
    DATA_DIR = r"D:\SleepProject\data_processed"
    SAVE_DIR = r"D:\SleepProject\checkpoints"
    
    # 数据参数
    NUM_SUBJECTS = 10
    NUM_CLASSES = 5  # Wake, N1, N2, N3, REM
    SAMPLE_RATE = 100
    EPOCH_LENGTH = 30  # 秒
    SEQ_LEN = SAMPLE_RATE * EPOCH_LENGTH  # 3000
    
    # 通道配置 (根据ISRUC-S3)
    # EEG: 6通道, EOG: 2通道, EMG: 1通道
    EEG_CHANNELS = ['F3-A2', 'C3-A2', 'O1-A2', 'F4-A1', 'C4-A1', 'O2-A1']
    EOG_CHANNELS = ['LOC-A2', 'ROC-A1']
    EMG_CHANNELS = ['X1']  # Chin EMG
    
    # 如果通道名不匹配，使用索引
    EEG_CH_IDX = [0, 1, 2, 3, 4, 5]  # 前6个通道作为EEG
    EOG_CH_IDX = [6, 7]              # 第7-8个通道作为EOG
    EMG_CH_IDX = [8]                 # 第9个通道作为EMG
    
    # 模型参数
    FEATURE_DIM = 128
    HIDDEN_DIM = 256
    
    # 训练参数
    BATCH_SIZE = 64
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    
    # 对比学习参数
    TEMPERATURE = 0.1
    
    # 不确定性估计参数
    NUM_MASKS = 9  # T in paper
    MASK_RATIO = 0.15  # η in paper
    
    # 交叉验证
    NUM_FOLDS = 5
    
    # 设备
    DEVICE = 'cuda'
    
    # 随机种子
    SEED = 42
