"""快速测试脚本 - 验证代码是否能正常运行"""
import torch
from config import Config
from models import SleepSMC
from losses import SleepSMCLoss

def quick_test():
    print("="*50)
    print("SleepSMC 快速测试")
    print("="*50)
    
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 创建模型
    model = SleepSMC(config).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建假数据
    batch_size = 4
    x_eeg = torch.randn(batch_size, len(config.EEG_CH_IDX), config.SEQ_LEN).to(device)
    x_eog = torch.randn(batch_size, len(config.EOG_CH_IDX), config.SEQ_LEN).to(device)
    x_emg = torch.randn(batch_size, len(config.EMG_CH_IDX), config.SEQ_LEN).to(device)
    y = torch.randint(0, config.NUM_CLASSES, (batch_size,)).to(device)
    
    print(f"\n输入形状:")
    print(f"  EEG: {x_eeg.shape}")
    print(f"  EOG: {x_eog.shape}")
    print(f"  EMG: {x_emg.shape}")
    
    # 前向传播
    outputs = model(x_eeg, x_eog, x_emg, mode='multimodal')
    print(f"\n输出形状:")
    print(f"  logits: {outputs['logits'].shape}")
    print(f"  features_eeg: {outputs['features_eeg'].shape}")
    
    # 损失计算
    criterion = SleepSMCLoss(config)
    loss, loss_dict = criterion(model, x_eeg, x_eog, x_emg, y)
    print(f"\n损失值:")
    for k, v in loss_dict.items():
        print(f"  {k}: {v:.4f}")
    
    # 反向传播测试
    loss.backward()
    print("\n✅ 反向传播成功!")
    
    print("\n" + "="*50)
    print("所有测试通过!")
    print("="*50)

if __name__ == '__main__':
    quick_test()
