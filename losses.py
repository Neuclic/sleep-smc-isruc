import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

class UncertaintyEstimator:
    """
    不确定性估计器
    通过多轮随机mask估计辅助模态的可靠性
    """
    
    def __init__(self, config=None):
        self.config = config or Config()
        self.num_masks = self.config.NUM_MASKS
        self.mask_ratio = self.config.MASK_RATIO
    
    def apply_random_mask(self, x):
        """
        对输入信号应用随机mask
        Args:
            x: (batch, channels, seq_len)
        Returns:
            masked_x: 被mask后的信号
        """
        batch_size, channels, seq_len = x.shape
        
        # 计算需要mask的长度
        mask_len = int(seq_len * self.mask_ratio)
        
        # 为每个样本生成随机起始位置
        masked_x = x.clone()
        for b in range(batch_size):
            start_idx = torch.randint(0, max(1, seq_len - mask_len), (1,)).item()
            end_idx = min(start_idx + mask_len, seq_len)
            masked_x[b, :, start_idx:end_idx] = 0
        
        return masked_x
    
    @torch.no_grad()
    def estimate_uncertainty(self, model, x, y, modality='eog'):
        """
        估计模态的不确定性方差
        Args:
            model: SleepSMC模型
            x: 输入信号
            y: 真实标签
            modality: 模态类型
        Returns:
            uncertainty_variance: 不确定性方差
        """
        model.eval()
        
        confidence_scores = []
        
        for t in range(self.num_masks):
            # 应用随机mask
            x_masked = self.apply_random_mask(x)
            
            # 获取预测
            logits, _ = model.forward_unimodal(x_masked, modality)
            probs = F.softmax(logits, dim=1)
            
            # 获取正确类别的置信度
            batch_size = x.shape[0]
            correct_probs = probs[torch.arange(batch_size, device=x.device), y]
            confidence_scores.append(correct_probs)
        
        # 堆叠: (T, batch)
        confidence_scores = torch.stack(confidence_scores, dim=0)
        
        # 计算方差 (Eq. 5)
        mean_conf = confidence_scores.mean(dim=0)
        variance = ((confidence_scores - mean_conf.unsqueeze(0)) ** 2).mean(dim=0)
        
        model.train()
        
        return variance


class SupervisedContrastiveLoss(nn.Module):
    """
    监督模态级实例对比损失
    Eq. 9 in paper
    """
    
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, features, labels, weights=None):
        """
        Args:
            features: (U*batch, feature_dim) 所有模态级实例的特征
            labels: (U*batch,) 对应的标签
            weights: (U*batch,) 特征权重 (辅助模态的不确定性权重)
        """
        device = features.device
        batch_size = features.shape[0]
        
        if batch_size <= 1:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # L2归一化
        features = F.normalize(features, dim=1)
        
        # 如果有权重，应用到特征上
        if weights is not None:
            features = features * weights.unsqueeze(1)
            features = F.normalize(features, dim=1)
        
        # 计算相似度矩阵
        similarity_matrix = torch.matmul(features, features.T) / self.temperature
        
        # 创建标签mask
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        
        # 移除对角线 (自身)
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size).to(device)
        mask = mask * logits_mask
        
        # 计算对比损失
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)
        
        # 只对正样本对计算损失
        mask_sum = mask.sum(dim=1)
        mask_sum = torch.clamp(mask_sum, min=1)  # 避免除零
        
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / mask_sum
        
        loss = -mean_log_prob_pos.mean()
        
        return loss


class SleepSMCLoss(nn.Module):
    """
    SleepSMC总损失函数
    L_total = Σ L_cls^u + L_Con
    """
    
    def __init__(self, config=None):
        super().__init__()
        self.config = config or Config()
        
        self.ce_loss = nn.CrossEntropyLoss()
        self.contrastive_loss = SupervisedContrastiveLoss(self.config.TEMPERATURE)
        self.uncertainty_estimator = UncertaintyEstimator(self.config)
    
    def compute_uncertainty_weights(self, model, x_eeg, x_eog, x_emg, y, primary_modality='eeg'):
        """
        计算辅助模态的不确定性权重
        Eq. 6, 7 in paper
        
        Args:
            model: SleepSMC模型
            x_eeg, x_eog, x_emg: 三个模态的输入
            y: 标签
            primary_modality: 主模态
        
        Returns:
            weight_dict: 各模态的权重字典
        """
        device = x_eeg.device
        batch_size = x_eeg.shape[0]
        
        # 确定辅助模态
        modality_data = {
            'eeg': x_eeg,
            'eog': x_eog,
            'emg': x_emg
        }
        
        aux_modalities = [m for m in ['eeg', 'eog', 'emg'] if m != primary_modality]
        
        # 估计不确定性
        uncertainties = {}
        for modality in aux_modalities:
            x = modality_data[modality]
            r = self.uncertainty_estimator.estimate_uncertainty(model, x, y, modality)
            uncertainties[modality] = r
        
        # Eq. 6: z = exp(-r)
        z_values = {m: torch.exp(-r) for m, r in uncertainties.items()}
        
        # Eq. 7: softmax归一化并乘以(U-1)
        z_stack = torch.stack([z_values[m] for m in aux_modalities], dim=0)  # (num_aux, batch)
        weights_normalized = F.softmax(z_stack / self.config.TEMPERATURE, dim=0) * len(aux_modalities)
        
        # 返回字典形式的权重
        weight_dict = {}
        for i, modality in enumerate(aux_modalities):
            weight_dict[modality] = weights_normalized[i]
        
        # 主模态权重为1
        weight_dict[primary_modality] = torch.ones(batch_size, device=device)
        
        return weight_dict
    
    def forward(self, model, x_eeg, x_eog, x_emg, y, primary_modality='eeg', 
                use_uncertainty=True, use_contrastive=True):
        """
        计算总损失
        
        Args:
            model: SleepSMC模型
            x_eeg, x_eog, x_emg: 三个模态的输入
            y: 标签
            primary_modality: 主模态
            use_uncertainty: 是否使用不确定性加权
            use_contrastive: 是否使用对比损失
        
        Returns:
            total_loss: 总损失
            loss_dict: 各项损失的字典
        """
        device = x_eeg.device
        batch_size = x_eeg.shape[0]
        
        # 前向传播获取特征和logits
        outputs = model(x_eeg, x_eog, x_emg, mode='multimodal')
        
        # 1. 模态特定分类损失 (Eq. 1)
        loss_cls_eeg = self.ce_loss(outputs['logits_eeg'], y)
        loss_cls_eog = self.ce_loss(outputs['logits_eog'], y)
        loss_cls_emg = self.ce_loss(outputs['logits_emg'], y)
        loss_cls_total = loss_cls_eeg + loss_cls_eog + loss_cls_emg
        
        # 2. 计算不确定性权重 (如果启用)
        if use_uncertainty and use_contrastive:
            weight_dict = self.compute_uncertainty_weights(
                model, x_eeg, x_eog, x_emg, y, primary_modality
            )
        else:
            weight_dict = {
                'eeg': torch.ones(batch_size, device=device),
                'eog': torch.ones(batch_size, device=device),
                'emg': torch.ones(batch_size, device=device)
            }
        
        # 3. 监督对比损失 (Eq. 9)
        if use_contrastive:
            # 获取加权特征 (Eq. 8)
            f_eeg = outputs['features_eeg']
            f_eog = outputs['features_eog'] * weight_dict['eog'].unsqueeze(1)
            f_emg = outputs['features_emg'] * weight_dict['emg'].unsqueeze(1)
            
            # 如果主模态不是EEG，也需要加权
            if primary_modality != 'eeg':
                f_eeg = f_eeg * weight_dict['eeg'].unsqueeze(1)
            if primary_modality != 'eog':
                f_eog = outputs['features_eog'] * weight_dict['eog'].unsqueeze(1)
            if primary_modality != 'emg':
                f_emg = outputs['features_emg'] * weight_dict['emg'].unsqueeze(1)
            
            # 拼接所有模态级实例的特征
            # features: (3*batch, feature_dim)
            all_features = torch.cat([f_eeg, f_eog, f_emg], dim=0)
            
            # 标签重复3次 (每个模态)
            all_labels = torch.cat([y, y, y], dim=0)
            
            # 权重拼接
            all_weights = torch.cat([
                weight_dict['eeg'],
                weight_dict['eog'],
                weight_dict['emg']
            ], dim=0)
            
            loss_con = self.contrastive_loss(all_features, all_labels, all_weights)
        else:
            loss_con = torch.tensor(0.0, device=device)
        
        # 4. 总损失 (Eq. 10)
        total_loss = loss_cls_total + loss_con
        
        loss_dict = {
            'total': total_loss.item(),
            'cls_eeg': loss_cls_eeg.item(),
            'cls_eog': loss_cls_eog.item(),
            'cls_emg': loss_cls_emg.item(),
            'cls_total': loss_cls_total.item(),
            'contrastive': loss_con.item() if isinstance(loss_con, torch.Tensor) else loss_con
        }
        
        return total_loss, loss_dict

