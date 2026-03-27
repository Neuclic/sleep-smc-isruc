import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

class DualScaleCNN(nn.Module):
    """
    FeatureNet的双尺度CNN特征提取器
    论文中使用的backbone
    """
    
    def __init__(self, in_channels, feature_dim=128):
        super().__init__()
        
        # 小尺度分支 (捕获高频特征)
        self.small_scale = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=50, stride=6, padding=24),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=8, stride=8),
            
            nn.Conv1d(64, 128, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4)
        )
        
        # 大尺度分支 (捕获低频特征)
        self.large_scale = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=400, stride=50, padding=200),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
            
            nn.Conv1d(64, 128, kernel_size=6, stride=1, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            
            nn.Conv1d(128, 128, kernel_size=6, stride=1, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            
            nn.Conv1d(128, 128, kernel_size=6, stride=1, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # 自适应池化确保输出维度一致
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        
        # 特征融合
        self.fc = nn.Sequential(
            nn.Linear(256, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
    
    def forward(self, x):
        # x: (batch, channels, seq_len)
        
        # 双尺度特征提取
        small_feat = self.small_scale(x)
        large_feat = self.large_scale(x)
        
        # 自适应池化
        small_feat = self.adaptive_pool(small_feat).squeeze(-1)
        large_feat = self.adaptive_pool(large_feat).squeeze(-1)
        
        # 拼接
        feat = torch.cat([small_feat, large_feat], dim=1)
        
        # 全连接
        feat = self.fc(feat)
        
        return feat


class ModalitySpecificEncoder(nn.Module):
    """模态特定的特征提取器"""
    
    def __init__(self, in_channels, feature_dim=128):
        super().__init__()
        self.encoder = DualScaleCNN(in_channels, feature_dim)
    
    def forward(self, x):
        return self.encoder(x)


class ModalityClassifier(nn.Module):
    """模态特定的分类器"""
    
    def __init__(self, feature_dim=128, num_classes=5):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        return self.classifier(x)

class UncertaintyAwareFusion(nn.Module):
    """基于不确定性的动态模态融合"""
    def __init__(self, num_classes=5):
        super().__init__()
        self.num_classes = num_classes
        
    def forward(self, logits_list):
        """
        Args:
            logits_list: [logits_eeg, logits_eog, logits_emg]，每个形状 (batch, num_classes)
        Returns:
            fused_logits: (batch, num_classes)
        """
        # 计算每个模态的置信度（熵越低，置信度越高）
        weights = []
        for logits in logits_list:
            probs = F.softmax(logits, dim=1)
            # 计算熵：H = -sum(p * log(p))
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1, keepdim=True)
            # 熵越低，权重越高（取负数再 softmax）
            confidence = -entropy
            weights.append(confidence)
        
        # 归一化权重
        weights = torch.cat(weights, dim=1)  # (batch, 3)
        weights = F.softmax(weights, dim=1)  # 归一化
        
        # 加权融合
        logits_stack = torch.stack(logits_list, dim=2)  # (batch, num_classes, 3)
        weights = weights.unsqueeze(1)  # (batch, 1, 3)
        fused_logits = torch.sum(logits_stack * weights, dim=2)  # (batch, num_classes)
        
        return fused_logits


class SleepSMC(nn.Module):
    """
    SleepSMC: Ubiquitous Sleep Staging via Supervised Multimodal Coordination
    """
    
    def __init__(self, config=None):
        super().__init__()
        self.config = config or Config()
        
        # 获取通道数
        self.eeg_channels = len(self.config.EEG_CH_IDX)
        self.eog_channels = len(self.config.EOG_CH_IDX)
        self.emg_channels = len(self.config.EMG_CH_IDX)
        
        feature_dim = self.config.FEATURE_DIM
        num_classes = self.config.NUM_CLASSES
        
        # 模态特定特征提取器 G_f^u
        self.eeg_encoder = ModalitySpecificEncoder(self.eeg_channels, feature_dim)
        self.eog_encoder = ModalitySpecificEncoder(self.eog_channels, feature_dim)
        self.emg_encoder = ModalitySpecificEncoder(self.emg_channels, feature_dim)
        
        # 模态特定分类器 G_y^u
        self.eeg_classifier = ModalityClassifier(feature_dim, num_classes)
        self.eog_classifier = ModalityClassifier(feature_dim, num_classes)
        self.emg_classifier = ModalityClassifier(feature_dim, num_classes)
        
        # 多模态融合分类器 (用于多模态测试)
        self.fusion_classifier = ModalityClassifier(feature_dim * 3, num_classes)

        self.fusion_weights = nn.Parameter(torch.ones(3))  # [EEG, EOG, EMG]
        self.fusion = UncertaintyAwareFusion(num_classes=config.NUM_CLASSES)


    
    def extract_features(self, x_eeg, x_eog, x_emg):
        """提取各模态特征"""
        f_eeg = self.eeg_encoder(x_eeg)
        f_eog = self.eog_encoder(x_eog)
        f_emg = self.emg_encoder(x_emg)
        return f_eeg, f_eog, f_emg
    
    def forward(self, x_eeg, x_eog, x_emg, mode='multimodal'):
        """
        前向传播
        Args:
            x_eeg: EEG信号 (batch, eeg_channels, seq_len)
            x_eog: EOG信号 (batch, eog_channels, seq_len)
            x_emg: EMG信号 (batch, emg_channels, seq_len)
            mode: 'multimodal', 'eeg', 'eog', 'emg'
        """
        # 提取特征
        f_eeg, f_eog, f_emg = self.extract_features(x_eeg, x_eog, x_emg)
        
        # 各模态分类logits
        logits_eeg = self.eeg_classifier(f_eeg)
        logits_eog = self.eog_classifier(f_eog)
        logits_emg = self.emg_classifier(f_emg)
        
        # 根据模式选择输出
        if mode == 'multimodal':
            # 多模态融合
            logits = self.fusion([logits_eeg, logits_eog, logits_emg])
        elif mode == 'eeg':
            logits = logits_eeg
        elif mode == 'eog':
            logits = logits_eog
        elif mode == 'emg':
            logits = logits_emg
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        return {
            'logits': logits,
            'logits_eeg': logits_eeg,
            'logits_eog': logits_eog,
            'logits_emg': logits_emg,
            'features_eeg': f_eeg,
            'features_eog': f_eog,
            'features_emg': f_emg
        }
    
    def forward_unimodal(self, x, modality='eeg'):
        """单模态前向传播 (测试时使用)"""
        if modality == 'eeg':
            f = self.eeg_encoder(x)
            logits = self.eeg_classifier(f)
        elif modality == 'eog':
            f = self.eog_encoder(x)
            logits = self.eog_classifier(f)
        elif modality == 'emg':
            f = self.emg_encoder(x)
            logits = self.emg_classifier(f)
        else:
            raise ValueError(f"Unknown modality: {modality}")
        
        return logits, f
