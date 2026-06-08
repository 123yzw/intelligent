"""精度验证报告图表生成（误差分布、预测-真值散点图）"""
import os
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def _ensure_dir(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def plot_error_histogram(errors, title, filepath, xlabel='相对误差 (%)'):
    """误差分布直方图"""
    if not _HAS_MPL or len(errors) == 0:
        return None
    _ensure_dir(os.path.dirname(filepath))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(errors, bins=50, color='#2563eb', edgecolor='white', alpha=0.85)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Count')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filepath, dpi=120)
    plt.close(fig)
    return filepath


def plot_scatter(pred, true, title, filepath, xlabel='WNTR 真值', ylabel='PINN 预测'):
    """预测值 vs 真值散点图"""
    if not _HAS_MPL or len(pred) == 0:
        return None
    _ensure_dir(os.path.dirname(filepath))
    pred = np.asarray(pred).flatten()
    true = np.asarray(true).flatten()
    if len(pred) > 5000:
        idx = np.random.choice(len(pred), 5000, replace=False)
        pred, true = pred[idx], true[idx]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(true, pred, s=4, alpha=0.25, color='#2563eb')
    lo = min(np.min(true), np.min(pred))
    hi = max(np.max(true), np.max(pred))
    ax.plot([lo, hi], [lo, hi], 'r--', linewidth=1, label='y=x')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filepath, dpi=120)
    plt.close(fig)
    return filepath


def generate_verification_charts(report_name, pred_heads, true_heads,
                                 pred_flows=None, true_flows=None,
                                 output_dir='reports'):
    """生成模块4精度验证图表，返回图表路径字典"""
    charts = {}
    rel_errors = np.abs((pred_heads - true_heads) / (np.abs(true_heads) + 1e-8)) * 100

    head_hist = os.path.join(output_dir, f'{report_name}_head_error_hist.png')
    charts['head_error_histogram'] = plot_error_histogram(
        rel_errors.flatten(),
        'Node Head Relative Error Distribution',
        head_hist,
        xlabel='Relative Error (%)',
    )
    head_scatter = os.path.join(output_dir, f'{report_name}_head_scatter.png')
    charts['head_scatter'] = plot_scatter(
        pred_heads, true_heads,
        'Node Head: PINN vs WNTR',
        head_scatter,
        xlabel='WNTR Head (m)', ylabel='PINN Head (m)',
    )

    if pred_flows is not None and true_flows is not None:
        flow_rel = np.abs((pred_flows - true_flows) / (np.abs(true_flows) + 1e-8)) * 100
        flow_hist = os.path.join(output_dir, f'{report_name}_flow_error_hist.png')
        charts['flow_error_histogram'] = plot_error_histogram(
            flow_rel.flatten(),
            'Link Flow Relative Error (reference only)',
            flow_hist,
            xlabel='Relative Error (%)',
        )
        flow_scatter = os.path.join(output_dir, f'{report_name}_flow_scatter.png')
        charts['flow_scatter'] = plot_scatter(
            pred_flows, true_flows,
            'Link Flow: PINN vs WNTR (reference)',
            flow_scatter,
            xlabel='WNTR Flow (m3/s)', ylabel='PINN Flow (m3/s)',
        )

    return {k: v for k, v in charts.items() if v is not None}
