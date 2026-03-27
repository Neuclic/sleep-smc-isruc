import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from config import Config

class ISRUCDataset(Dataset):
    """ISRUC-S3 数据集"""
    
    def __init__(self, subjects, config=None, transform=None):
        """
        Args:
            subjects: 受试者ID列表
            config: 配置对象
            transform: 数据增强
        """
        self.config = config or Config()
        self.transform = transform
        
        self.data_eeg = []
        self.data_eog = []
        self.data_emg = []
        self.labels = []
        
        for subj_id in subjects:
            self._load_subject(subj_id)
    
    def _load_subject(self, subj_id):
        """加载单个受试者数据"""
        file_path = os.path.join(self.config.DATA_DIR, f"subject{subj_id}.npz")
        
        if not os.path.exists(file_path):
            print(f"警告: 文件不存在 {file_path}")
            return
        
        data = np.load(file_path)
        x = data['x']  # (n_epochs, n_channels, seq_len)
        y = data['y']  # (n_epochs,)
        
        # 标签映射: ISRUC使用 0-5, 需要映射到 0-4
        # 0: Wake, 1: N1, 2: N2, 3: N3, 5: REM -> 0,1,2,3,4
        label_map = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}
        y_mapped = np.array([label_map.get(int(label), -1) for label in y])
        
        # 过滤无效标签
        valid_mask = y_mapped >= 0
        x = x[valid_mask]
        y_mapped = y_mapped[valid_mask]
        
        # 分离模态
        n_channels = x.shape[1]
        
        # 根据实际通道数调整索引
        eeg_idx = [i for i in self.config.EEG_CH_IDX if i < n_channels]
        eog_idx = [i for i in self.config.EOG_CH_IDX if i < n_channels]
        emg_idx = [i for i in self.config.EMG_CH_IDX if i < n_channels]
        
        # 如果通道不足，使用可用的通道
        if len(eeg_idx) == 0:
            eeg_idx = list(range(min(6, n_channels)))
        if len(eog_idx) == 0:
            eog_idx = [min(6, n_channels-1)] if n_channels > 6 else [0]
        if len(emg_idx) == 0:
            emg_idx = [min(8, n_channels-1)] if n_channels > 8 else [0]
        
        x_eeg = x[:, eeg_idx, :]
        x_eog = x[:, eog_idx, :]
        x_emg = x[:, emg_idx, :]
        
        self.data_eeg.append(x_eeg)
        self.data_eog.append(x_eog)
        self.data_emg.append(x_emg)
        self.labels.append(y_mapped)
    
    def _finalize(self):
        """合并所有数据"""
        if len(self.data_eeg) > 0:
            self.data_eeg = np.concatenate(self.data_eeg, axis=0)
            self.data_eog = np.concatenate(self.data_eog, axis=0)
            self.data_emg = np.concatenate(self.data_emg, axis=0)
            self.labels = np.concatenate(self.labels, axis=0)
        else:
            self.data_eeg = np.array([])
            self.data_eog = np.array([])
            self.data_emg = np.array([])
            self.labels = np.array([])
    
    def __len__(self):
        if isinstance(self.data_eeg, list):
            self._finalize()
        return len(self.labels)
    
    def __getitem__(self, idx):
        if isinstance(self.data_eeg, list):
            self._finalize()
        
        x_eeg = torch.FloatTensor(self.data_eeg[idx])
        x_eog = torch.FloatTensor(self.data_eog[idx])
        x_emg = torch.FloatTensor(self.data_emg[idx])
        y = torch.LongTensor([self.labels[idx]])[0]
        
        # 标准化
        x_eeg = self._normalize(x_eeg)
        x_eog = self._normalize(x_eog)
        x_emg = self._normalize(x_emg)
        
        return x_eeg, x_eog, x_emg, y
    
    def _normalize(self, x):
        """Z-score标准化"""
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + 1e-8
        return (x - mean) / std


def get_fold_data(fold_idx, config=None):
    """获取交叉验证的训练集和测试集"""
    config = config or Config()
    
    all_subjects = list(range(1, config.NUM_SUBJECTS + 1))
    fold_size = len(all_subjects) // config.NUM_FOLDS
    
    # 测试集
    test_start = fold_idx * fold_size
    test_end = test_start + fold_size if fold_idx < config.NUM_FOLDS - 1 else len(all_subjects)
    original_test_subjects = all_subjects[test_start:test_end]
    
    # 训练集（所有非测试被试）
    train_subjects = [s for s in all_subjects if s not in original_test_subjects]
    
    val_size = max(1, len(original_test_subjects) // 5)  # 测试集的20%作为验证集
    
    if val_size > 0 and len(original_test_subjects) > 1:
        val_subjects = original_test_subjects[-val_size:]  # 从测试集抽取部分作为验证集
        test_subjects = original_test_subjects  # 测试集保持完整，包含验证集
    else:
        val_subjects = original_test_subjects
        test_subjects = original_test_subjects
    # ================================================
    
    print(f"Fold {fold_idx}: Train={len(train_subjects)}, Val={len(val_subjects)}, Test={len(test_subjects)}")
    
    train_dataset = ISRUCDataset(train_subjects, config)
    val_dataset = ISRUCDataset(val_subjects, config)
    test_dataset = ISRUCDataset(test_subjects, config)
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE,
                              shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE,
                            shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE,
                             shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader
