import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
import random
import os

def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_metrics(y_true, y_pred, num_classes=5):
    """
    计算评估指标
    
    Returns:
        metrics: 包含accuracy, macro_f1, kappa, per_class_f1的字典
    """
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)
    
    # 每个类别的F1
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    # 确保有5个类别的F1值
    if len(per_class_f1) < num_classes:
        full_f1 = np.zeros(num_classes)
        for i, f1_val in enumerate(per_class_f1):
            if i < num_classes:
                full_f1[i] = f1_val
        per_class_f1 = full_f1
    
    metrics = {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'kappa': kappa,
        'f1_wake': per_class_f1[0] if len(per_class_f1) > 0 else 0,
        'f1_n1': per_class_f1[1] if len(per_class_f1) > 1 else 0,
        'f1_n2': per_class_f1[2] if len(per_class_f1) > 2 else 0,
        'f1_n3': per_class_f1[3] if len(per_class_f1) > 3 else 0,
        'f1_rem': per_class_f1[4] if len(per_class_f1) > 4 else 0,
    }
    
    return metrics

def print_metrics(metrics, prefix=''):
    """打印评估指标"""
    print(f"{prefix}Accuracy: {metrics['accuracy']:.4f} | "
          f"Macro F1: {metrics['macro_f1']:.4f} | "
          f"Kappa: {metrics['kappa']:.4f}")
    print(f"{prefix}Per-class F1 - Wake: {metrics['f1_wake']:.4f}, "
          f"N1: {metrics['f1_n1']:.4f}, N2: {metrics['f1_n2']:.4f}, "
          f"N3: {metrics['f1_n3']:.4f}, REM: {metrics['f1_rem']:.4f}")

class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience=10, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model = None
    
    def __call__(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif self._is_improvement(score):
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
    
    def _is_improvement(self, score):
        if self.mode == 'max':
            return score > self.best_score + self.min_delta
        else:
            return score < self.best_score - self.min_delta
    
    def save_checkpoint(self, model):
        self.best_model = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
    def load_best_model(self, model):
        if self.best_model is not None:
            model.load_state_dict(self.best_model)

class AverageMeter:
    """计算和存储平均值和当前值"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def save_model(model, path, config=None, metrics=None):
    """保存模型"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'config': config.__dict__ if config else None,
        'metrics': metrics
    }
    
    torch.save(checkpoint, path)
    print(f"Model saved to {path}")

def load_model(model, path, device='cuda'):
    """加载模型"""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded from {path}")
    return checkpoint.get('metrics', None)
