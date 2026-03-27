import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np

from config import Config
from models import SleepSMC
from losses import SleepSMCLoss
from utils import (compute_metrics, print_metrics, EarlyStopping, 
                   AverageMeter, set_seed, save_model)

class Trainer:
    """SleepSMC训练器"""
    
    def __init__(self, config=None):
        self.config = config or Config()
        self.device = torch.device(self.config.DEVICE if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
    
    def train_epoch(self, model, train_loader, criterion, optimizer, primary_modality='eeg'):
        """训练一个epoch"""
        model.train()
        
        loss_meter = AverageMeter()
        all_preds = []
        all_labels = []
        
        pbar = tqdm(train_loader, desc='Training', leave=False)
        
        for batch in pbar:
            x_eeg, x_eog, x_emg, y = [b.to(self.device) for b in batch]
            
            optimizer.zero_grad()
            
            # 计算损失
            total_loss, loss_dict = criterion(
                model, x_eeg, x_eog, x_emg, y,
                primary_modality=primary_modality,
                use_uncertainty=True,
                use_contrastive=True
            )
            
            # 反向传播
            total_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # 记录损失
            loss_meter.update(total_loss.item(), x_eeg.size(0))
            
            # 获取预测 (使用主模态)
            with torch.no_grad():
                outputs = model(x_eeg, x_eog, x_emg, mode=primary_modality)
                preds = outputs['logits'].argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
            
            pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}'})
        
        # 计算指标
        metrics = compute_metrics(all_labels, all_preds, self.config.NUM_CLASSES)
        metrics['loss'] = loss_meter.avg
        
        return metrics
    
    @torch.no_grad()
    def evaluate(self, model, data_loader, mode='multimodal'):
        """评估模型"""
        model.eval()
        
        all_preds = []
        all_labels = []
        
        for batch in data_loader:
            x_eeg, x_eog, x_emg, y = [b.to(self.device) for b in batch]
            
            if mode == 'multimodal':
                outputs = model(x_eeg, x_eog, x_emg, mode='multimodal')
                preds = outputs['logits'].argmax(dim=1)
            elif mode == 'eeg':
                logits, _ = model.forward_unimodal(x_eeg, 'eeg')
                preds = logits.argmax(dim=1)
            elif mode == 'eog':
                logits, _ = model.forward_unimodal(x_eog, 'eog')
                preds = logits.argmax(dim=1)
            elif mode == 'emg':
                logits, _ = model.forward_unimodal(x_emg, 'emg')
                preds = logits.argmax(dim=1)
            else:
                raise ValueError(f"Unknown mode: {mode}")
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
        
        metrics = compute_metrics(all_labels, all_preds, self.config.NUM_CLASSES)
        
        return metrics
    
    def train(self, train_loader, val_loader, test_loader, 
              primary_modality='eeg', fold_idx=0):
        """
        完整训练流程
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            test_loader: 测试数据加载器
            primary_modality: 主模态
            fold_idx: 折数索引
        
        Returns:
            best_metrics: 最佳测试指标
        """
        # 初始化模型
        model = SleepSMC(self.config).to(self.device)
        
        # 损失函数
        criterion = SleepSMCLoss(self.config)
        
        # 优化器
        optimizer = Adam(
            model.parameters(),
            lr=self.config.LEARNING_RATE,
            weight_decay=self.config.WEIGHT_DECAY
        )
        
        # 学习率调度器
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.config.NUM_EPOCHS,
            eta_min=1e-6
        )
        
        # 早停
        early_stopping = EarlyStopping(patience=15, mode='max')
        
        print(f"\n{'='*60}")
        print(f"Fold {fold_idx + 1} | Primary Modality: {primary_modality.upper()}")
        print(f"{'='*60}")
        
        best_val_acc = 0
        best_test_metrics = None
        
        for epoch in range(self.config.NUM_EPOCHS):
            # 训练
            train_metrics = self.train_epoch(
                model, train_loader, criterion, optimizer, primary_modality
            )
            
            # 验证 (使用主模态)
            val_metrics = self.evaluate(model, val_loader, mode=primary_modality)
            
            # 更新学习率
            scheduler.step()
            
            # 打印进度
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"\nEpoch [{epoch+1}/{self.config.NUM_EPOCHS}]")
                print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
                      f"Acc: {train_metrics['accuracy']:.4f}")
                print(f"  Val   - Acc: {val_metrics['accuracy']:.4f}, "
                      f"F1: {val_metrics['macro_f1']:.4f}")
            
            # 保存最佳模型
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                
                # 测试 (多个模式)
                print(f"\n  [New Best] Testing...")
                
                # 多模态测试
                test_multi = self.evaluate(model, test_loader, mode='multimodal')
                print(f"  Test (Multimodal) - Acc: {test_multi['accuracy']:.4f}, "
                      f"F1: {test_multi['macro_f1']:.4f}, Kappa: {test_multi['kappa']:.4f}")
                
                # 单模态测试 (EEG)
                test_eeg = self.evaluate(model, test_loader, mode='eeg')
                print(f"  Test (EEG only)   - Acc: {test_eeg['accuracy']:.4f}, "
                      f"F1: {test_eeg['macro_f1']:.4f}, Kappa: {test_eeg['kappa']:.4f}")
                
                # 单模态测试 (EOG)
                test_eog = self.evaluate(model, test_loader, mode='eog')
                print(f"  Test (EOG only)   - Acc: {test_eog['accuracy']:.4f}, "
                      f"F1: {test_eog['macro_f1']:.4f}, Kappa: {test_eog['kappa']:.4f}")
                
                # 单模态测试 (EMG)
                test_emg = self.evaluate(model, test_loader, mode='emg')
                print(f"  Test (EMG only)   - Acc: {test_emg['accuracy']:.4f}, "
                      f"F1: {test_emg['macro_f1']:.4f}, Kappa: {test_emg['kappa']:.4f}")
                
                best_test_metrics = {
                    'multimodal': test_multi,
                    'eeg': test_eeg,
                    'eog': test_eog,
                    'emg': test_emg
                }
                
                # 保存模型
                save_path = f"{self.config.SAVE_DIR}/fold{fold_idx}_best.pt"
                save_model(model, save_path, self.config, best_test_metrics)
            
            # 早停检查
            if early_stopping(val_metrics['accuracy'], model):
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break
        
        # 加载最佳模型
        early_stopping.load_best_model(model)
        
        return best_test_metrics, model



