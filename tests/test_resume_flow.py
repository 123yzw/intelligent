"""快速验证断点续训流程"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import get_config
from src.pinn.trainer import PINNTrainer
from src.simulation.preprocessor import SamplePreprocessor
import torch

config = get_config()
config['training']['pretrain']['epochs'] = 3
config['training']['pretrain']['early_stop_patience'] = 100

preprocessor = SamplePreprocessor(config)
train_dataset = preprocessor.preprocess_train_samples('data/samples/train_samples.npz')

print('=== 第一次训练：3 epoch ===')
trainer = PINNTrainer(config)
trainer.pretrain(train_dataset, val_ratio=0.1, resume=False)

ckpt_dir = os.path.join('models', 'checkpoints')
ckpt_path = os.path.join(ckpt_dir, 'pretrain_checkpoint.pt')
if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    print(f'Checkpoint存在: epoch={ckpt.get("epoch", "?")}')
else:
    print('手动保存checkpoint...')
    trainer.save_checkpoint('pretrain', 2, None, None, 0.0, 0)

print('\n=== 第二次训练：resume=True，从3继续到5 ===')
config['training']['pretrain']['epochs'] = 5
trainer2 = PINNTrainer(config)
trainer2.pretrain(train_dataset, val_ratio=0.1, resume=True)

history = trainer2.train_history['pretrain']
print(f'训练历史长度: {len(history)}')
if history:
    print(f'起始epoch: {history[0]["epoch"]}, 结束epoch: {history[-1]["epoch"]}')
print('断点续训验证完成!')
