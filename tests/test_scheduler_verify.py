import torch
import torch.optim as optim
import sys
sys.path.insert(0, '.')

print('=== 验证scheduler.step()修复效果 ===\n')

model = torch.nn.Linear(10, 5)

# 修复前：scheduler.step(epoch) - 整数步进
optimizer1 = optim.Adam(model.parameters(), lr=1e-4)
scheduler1 = optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer1, T_0=100, T_mult=2, eta_min=5e-5
)
lrs_before = []
for epoch in range(5):
    for batch_idx in range(10):
        # 旧方式：每个epoch只调一次，传入整数epoch
        pass
    scheduler1.step(epoch)
    lrs_before.append(optimizer1.param_groups[0]['lr'])

# 修复后：scheduler.step(epoch_progress) - batch级平滑
optimizer2 = optim.Adam(model.parameters(), lr=1e-4)
scheduler2 = optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer2, T_0=100, T_mult=2, eta_min=5e-5
)
lrs_after = []
for epoch in range(5):
    for batch_idx in range(10):
        epoch_progress = epoch + batch_idx / 10
        scheduler2.step(epoch_progress)
        lrs_after.append(optimizer2.param_groups[0]['lr'])

print('修复前 (scheduler.step(epoch) - 整数步进):')
print(f'  5个epoch的LR: {[f"{lr:.8f}" for lr in lrs_before]}')
print(f'  LR变化次数: {len(set([round(lr, 10) for lr in lrs_before]))}')

print('\n修复后 (scheduler.step(epoch_progress) - batch级平滑):')
print(f'  前10步LR: {[f"{lr:.8f}" for lr in lrs_after[:10]]}')
print(f'  后10步LR: {[f"{lr:.8f}" for lr in lrs_after[40:50]]}')
print(f'  LR变化次数: {len(set([round(lr, 10) for lr in lrs_after]))}')

# 用更小的T_0验证
optimizer3 = optim.Adam(model.parameters(), lr=1e-4)
scheduler3 = optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer3, T_0=10, T_mult=1, eta_min=5e-5
)
lrs_small = []
for epoch in range(5):
    for batch_idx in range(10):
        epoch_progress = epoch + batch_idx / 10
        scheduler3.step(epoch_progress)
        lrs_small.append(optimizer3.param_groups[0]['lr'])

print('\n小周期验证 (T_0=10):')
print(f'  LR变化: {[f"{lr:.6f}" for lr in lrs_small]}')
unique = len(set([round(lr, 8) for lr in lrs_small]))
print(f'  50步中有{unique}个不同LR值')
print(f'  LR从{lrs_small[0]:.6f}平滑变化到{lrs_small[-1]:.6f}')
