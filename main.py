import os
import numpy as np
import torch
from config import Config
from dataset import get_fold_data
from train import Trainer
from utils import set_seed, print_metrics

def run_cross_validation(config=None, primary_modality='eeg'):
    """
    运行交叉验证实验
    
    Args:
        config: 配置对象
        primary_modality: 主模态 ('eeg', 'eog', 'emg')
    """
    config = config or Config()
    set_seed(config.SEED)
    
    # 创建保存目录
    os.makedirs(config.SAVE_DIR, exist_ok=True)
    
    trainer = Trainer(config)
    
    all_results = {
        'multimodal': [],
        'eeg': [],
        'eog': [],
        'emg': []
    }
    
    print("="*70)
    print(f"SleepSMC Training - Primary Modality: {primary_modality.upper()}")
    print(f"Dataset: ISRUC-S3 | Subjects: {config.NUM_SUBJECTS}")
    print(f"Epochs: {config.NUM_EPOCHS} | Batch Size: {config.BATCH_SIZE}")
    print("="*70)
    
    for fold_idx in range(config.NUM_FOLDS):
        print(f"\n{'#'*70}")
        print(f"# FOLD {fold_idx + 1}/{config.NUM_FOLDS}")
        print(f"{'#'*70}")
        
        # 获取数据
        train_loader, val_loader, test_loader = get_fold_data(fold_idx, config)
        
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")
        print(f"Test samples: {len(test_loader.dataset)}")
        
        # 训练
        fold_metrics, model = trainer.train(
            train_loader, val_loader, test_loader,
            primary_modality=primary_modality,
            fold_idx=fold_idx
        )
        
        if fold_metrics is not None:
            for mode in all_results.keys():
                all_results[mode].append(fold_metrics[mode])
    
    # 汇总结果
    print("\n" + "="*70)
    print("FINAL RESULTS (Cross-Validation Average)")
    print("="*70)
    
    for mode in ['multimodal', 'eeg', 'eog', 'emg']:
        if len(all_results[mode]) > 0:
            avg_metrics = {}
            for key in all_results[mode][0].keys():
                values = [r[key] for r in all_results[mode]]
                avg_metrics[key] = np.mean(values)
                avg_metrics[f'{key}_std'] = np.std(values)
            
            print(f"\n[{mode.upper()}]")
            print(f"  Accuracy: {avg_metrics['accuracy']:.4f} ± {avg_metrics['accuracy_std']:.4f}")
            print(f"  Macro F1: {avg_metrics['macro_f1']:.4f} ± {avg_metrics['macro_f1_std']:.4f}")
            print(f"  Kappa:    {avg_metrics['kappa']:.4f} ± {avg_metrics['kappa_std']:.4f}")
            print(f"  Per-class F1:")
            print(f"    Wake: {avg_metrics['f1_wake']:.4f}, N1: {avg_metrics['f1_n1']:.4f}, "
                  f"N2: {avg_metrics['f1_n2']:.4f}, N3: {avg_metrics['f1_n3']:.4f}, "
                  f"REM: {avg_metrics['f1_rem']:.4f}")
    
    return all_results


def run_ablation_study(config=None):
    """
    消融实验：验证各模块的贡献
    """
    config = config or Config()
    set_seed(config.SEED)
    
    print("\n" + "="*70)
    print("ABLATION STUDY")
    print("="*70)
    
    # 这里可以通过修改训练参数来进行消融实验
    # 例如：关闭不确定性加权、关闭对比学习等
    
    ablation_configs = [
        {'name': 'Full Model (SleepSMC)', 'use_uncertainty': True, 'use_contrastive': True},
        {'name': 'w/o Uncertainty Weighting', 'use_uncertainty': False, 'use_contrastive': True},
        {'name': 'w/o Contrastive Learning', 'use_uncertainty': True, 'use_contrastive': False},
        {'name': 'Baseline (FeatureNet)', 'use_uncertainty': False, 'use_contrastive': False},
    ]
    
    for ablation_config in ablation_configs:
        print(f"\n--- {ablation_config['name']} ---")
        # 这里需要修改训练流程以支持消融实验
        # 实际实现时可以在Trainer中添加相应参数
        

def test_single_modality(config=None, model_path=None, modality='eeg'):
    """
    测试单模态性能
    
    Args:
        config: 配置对象
        model_path: 模型权重路径
        modality: 测试模态
    """
    from models import SleepSMC
    from utils import load_model
    
    config = config or Config()
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    model = SleepSMC(config).to(device)
    if model_path and os.path.exists(model_path):
        load_model(model, model_path, device)
    
    trainer = Trainer(config)
    
    print(f"\nTesting {modality.upper()} modality...")
    
    all_metrics = []
    for fold_idx in range(config.NUM_FOLDS):
        _, _, test_loader = get_fold_data(fold_idx, config)
        metrics = trainer.evaluate(model, test_loader, mode=modality)
        all_metrics.append(metrics)
        print(f"  Fold {fold_idx + 1}: Acc={metrics['accuracy']:.4f}, F1={metrics['macro_f1']:.4f}")
    
    # 平均结果
    avg_acc = np.mean([m['accuracy'] for m in all_metrics])
    avg_f1 = np.mean([m['macro_f1'] for m in all_metrics])
    avg_kappa = np.mean([m['kappa'] for m in all_metrics])
    
    print(f"\nAverage: Acc={avg_acc:.4f}, F1={avg_f1:.4f}, Kappa={avg_kappa:.4f}")
    
    return all_metrics


def visualize_features(config=None, model_path=None, fold_idx=0):
    """
    可视化特征分布 (t-SNE)
    """
    try:
        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt
    except ImportError:
        print("请安装 sklearn 和 matplotlib: pip install scikit-learn matplotlib")
        return
    
    from models import SleepSMC
    from utils import load_model
    
    config = config or Config()
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    model = SleepSMC(config).to(device)
    if model_path and os.path.exists(model_path):
        load_model(model, model_path, device)
    model.eval()
    
    # 获取测试数据
    _, _, test_loader = get_fold_data(fold_idx, config)
    
    features_dict = {'eeg': [], 'eog': [], 'emg': []}
    labels_list = []
    
    with torch.no_grad():
        for batch in test_loader:
            x_eeg, x_eog, x_emg, y = [b.to(device) for b in batch]
            
            outputs = model(x_eeg, x_eog, x_emg)
            
            features_dict['eeg'].append(outputs['features_eeg'].cpu().numpy())
            features_dict['eog'].append(outputs['features_eog'].cpu().numpy())
            features_dict['emg'].append(outputs['features_emg'].cpu().numpy())
            labels_list.append(y.cpu().numpy())
    
    # 合并
    for key in features_dict:
        features_dict[key] = np.concatenate(features_dict[key], axis=0)
    labels = np.concatenate(labels_list, axis=0)
    
    # t-SNE可视化
    stage_names = ['Wake', 'N1', 'N2', 'N3', 'REM']
    colors = ['red', 'orange', 'green', 'blue', 'purple']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, modality in enumerate(['eeg', 'eog', 'emg']):
        print(f"Computing t-SNE for {modality.upper()}...")
        
        tsne = TSNE(n_components=2, random_state=config.SEED, perplexity=30)
        features_2d = tsne.fit_transform(features_dict[modality])
        
        ax = axes[idx]
        for label_idx in range(5):
            mask = labels == label_idx
            ax.scatter(features_2d[mask, 0], features_2d[mask, 1],
                      c=colors[label_idx], label=stage_names[label_idx],
                      alpha=0.6, s=10)
        
        ax.set_title(f'{modality.upper()} Features')
        ax.legend(loc='upper right', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.tight_layout()
    save_path = os.path.join(config.SAVE_DIR, 'tsne_visualization.png')
    plt.savefig(save_path, dpi=150)
    print(f"t-SNE visualization saved to {save_path}")
    plt.show()


def visualize_uncertainty_weights(config=None, model_path=None, fold_idx=0):
    """
    可视化不确定性权重变化
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("请安装 matplotlib: pip install matplotlib")
        return
    
    print("\n可视化不确定性权重需要在训练过程中记录权重变化。")
    print("请参考论文Figure 3的实现方式，在训练循环中添加权重记录。")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='SleepSMC: Sleep Staging via Supervised Multimodal Coordination')
    
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'test', 'ablation', 'visualize'],
                        help='运行模式')
    parser.add_argument('--primary_modality', type=str, default='eeg',
                        choices=['eeg', 'eog', 'emg'],
                        help='主模态')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='数据目录')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='模型保存目录')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批次大小')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='学习率')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--model_path', type=str, default=None,
                        help='模型路径（用于测试）')
    
    args = parser.parse_args()
    
    # 配置
    config = Config()
    
    if args.data_dir:
        config.DATA_DIR = args.data_dir
    if args.save_dir:
        config.SAVE_DIR = args.save_dir
    config.BATCH_SIZE = args.batch_size
    config.NUM_EPOCHS = args.epochs
    config.LEARNING_RATE = args.lr
    config.DEVICE = args.device
    config.SEED = args.seed
    
    # 运行
    if args.mode == 'train':
        run_cross_validation(config, args.primary_modality)
    
    elif args.mode == 'test':
        test_single_modality(config, args.model_path, args.primary_modality)
    
    elif args.mode == 'ablation':
        run_ablation_study(config)
    
    elif args.mode == 'visualize':
        visualize_features(config, args.model_path)


if __name__ == '__main__':
    main()


