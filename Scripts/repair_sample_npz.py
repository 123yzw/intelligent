"""
修复已生成的样本 NPZ：将节点水头/管段流量重排为 PINN 拓扑顺序。

用法（项目根目录）:
  .venv\\Scripts\\python.exe scripts/repair_sample_npz.py
  .venv\\Scripts\\python.exe scripts/repair_sample_npz.py data/samples/train_samples.npz
"""
import argparse
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.simulation.preprocessor import SamplePreprocessor
from src.simulation.result_ordering import get_pinn_node_names, reorder_link_matrix


def repair_npz(path, backup=True):
    data = np.load(path, allow_pickle=True)
    if 'pinn_layout_version' in data.files:
        layout_v = int(np.asarray(data['pinn_layout_version']).reshape(-1)[0])
        if layout_v >= 2:
            print(f'  跳过(已是 pinn_layout_version={layout_v}): {path}')
            return
    pre = SamplePreprocessor()
    node_heads, link_flowrates = pre._align_sample_arrays_to_pinn(
        data['node_heads'], data['link_flowrates'], data
    )

    if 'link_index_names' in data.files:
        link_names = [str(n) for n in data['link_index_names'].tolist()]
        if link_flowrates.shape[1] == len(link_names):
            link_flowrates = reorder_link_matrix(link_flowrates, link_names)

    wntr_names = None
    if 'node_index_names' in data.files:
        wntr_names = np.array(data['node_index_names'], dtype=object)
    else:
        wntr_names = np.array(pre._get_legacy_wntr_node_index_order(), dtype=object)

    if backup:
        bak = path + '.bak'
        if not os.path.exists(bak):
            shutil.copy2(path, bak)
            print(f'  已备份: {bak}')

    payload = {k: data[k] for k in data.files if k not in (
        'node_heads', 'link_flowrates', 'pinn_layout_version',
        'node_index_names', 'link_index_names',
    )}
    payload['node_heads'] = node_heads
    payload['link_flowrates'] = link_flowrates
    payload['pinn_layout_version'] = np.array([2])
    payload['node_index_names'] = wntr_names
    if 'link_index_names' not in payload:
        from src.simulation.result_ordering import get_pinn_pipe_names
        payload['link_index_names'] = np.array(get_pinn_pipe_names(), dtype=object)

    np.savez_compressed(path, **payload)
    print(f'  已修复: {path} -> node_heads {node_heads.shape}, '
          f'pinn_nodes={len(get_pinn_node_names())}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('files', nargs='*', help='NPZ 路径，默认 data/samples/*_samples.npz')
    args = parser.parse_args()

    if args.files:
        paths = args.files
    else:
        sample_dir = os.path.join(ROOT, 'data', 'samples')
        paths = [
            os.path.join(sample_dir, f)
            for f in os.listdir(sample_dir)
            if f.endswith('_samples.npz')
        ] if os.path.isdir(sample_dir) else []

    if not paths:
        print('未找到样本文件')
        return 1

    for p in paths:
        if os.path.isfile(p):
            repair_npz(p)
    print('完成。请删除旧 checkpoint 后重新预训练。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
