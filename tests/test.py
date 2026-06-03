# import numpy as np
#
# # 加载样本
# train = np.load('../data/samples/train_samples.npz')
# test = np.load('../data/samples/test_samples.npz')
# norm = np.load('../data/samples/norm_params.npz')
#
# # 1. 形状验证
# print("📐 样本形状验证：")
# print(f"  训练集输入: {train['inputs'].shape}")   # 应为 (90000, 132)
# print(f"  训练集输出: {train['outputs'].shape}")  # 应为 (90000, 133)
# print(f"  测试集输入: {test['inputs'].shape}")    # 应为 (10000, 132)
# print(f"  测试集输出: {test['outputs'].shape}")   # 应为 (10000, 133)
#
# # 2. 正常/故障工况比例验证
# train_leak_area = train['inputs'][:, 31:96]  # 65个节点泄漏面积
# train_leak_mask = (train_leak_area > 0).any(axis=1)  # 有泄漏的样本
# train_normal_count = (~train_leak_mask).sum()
# train_fault_count = train_leak_mask.sum()
# print(f"\n📊 训练集工况分布：")
# print(f"  正常工况: {train_normal_count} 组 ({train_normal_count/len(train['inputs'])*100:.1f}%)")
# print(f"  故障工况: {train_fault_count} 组 ({train_fault_count/len(train['inputs'])*100:.1f}%)")
# print(f"  比例: {train_normal_count}:{train_fault_count} ≈ {train_normal_count/train_fault_count:.1f}:1")
#
# # 3. 归一化参数验证
# print(f"\n📏 归一化参数：")
# print(f"  input_min shape: {norm['input_min'].shape}")   # 应为 (132,)
# print(f"  input_max shape: {norm['input_max'].shape}")   # 应为 (132,)
# print(f"  output_min shape: {norm['output_min'].shape}") # 应为 (133,)
# print(f"  output_max shape: {norm['output_max'].shape}") # 应为 (133,)
#
# # 4. 单泄漏约束验证
# fault_samples = train['inputs'][train_leak_mask]
# leak_count_per_sample = (fault_samples[:, 31:96] > 0).sum(axis=1)
# multi_leak = (leak_count_per_sample > 1).sum()
# print(f"\n🔍 单泄漏约束检查：")
# print(f"  多泄漏样本数: {multi_leak} (应为0)")
# if multi_leak == 0:
#     print(f"  ✅ 所有故障样本均为单泄漏点")

import numpy as np
from pathlib import Path

# script_dir = Path(__file__).parent
# npz_path = script_dir.parent /'data'/ 'finetune' / 'finetune_samples.npz'

# script_dir = Path(__file__).parent
# npz_path = script_dir.parent /'data'/ 'sample_verify' / 'verify_samples.npz'

# 查看是否允许GPU训练
# import torch
# print(torch.cuda.is_available())




# script_dir = Path(__file__).parent
# npz_path = script_dir.parent /'data'/ 'samples' / 'train_samples.npz'
#
# # 加载文件
# data = np.load(npz_path)
# # 查看所有键名
# print("文件中包含的键：", list(data.keys()))
# # 或者 data.files 也可以
# print("files:", data.files)
#
# # 然后根据需要输出每个数组的形状
# for key in data.files:
#     print(f"{key}: {data[key].shape}")


# 查看.onnx文件内容
import onnx

model = onnx.load("../models/quick_test.onnx")
# 打印图的版本、生产者、节点数等
print(model.ir_version, model.producer_name)
# 遍历所有节点，看到的就是一个个算子和它们的连接
for node in model.graph.node:
    print(node.op_type, node.input, node.output)
# 查看初始值（权重）
for init in model.graph.initializer:
    print(init.name, init.dims)