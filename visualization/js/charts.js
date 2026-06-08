/**
 * Canvas 2D 图表：训练损失曲线、PINN/WNTR 对比柱状图、误差热力图
 */
class ChartsPanel {
    constructor() {
        this.lossCanvas = document.getElementById('chart-loss');
        this.compareCanvas = document.getElementById('chart-compare');
        this.heatmapCanvas = document.getElementById('chart-heatmap');
    }

    _setupCanvas(canvas) {
        if (!canvas) return null;
        const rect = canvas.parentElement.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        canvas.width = rect.width * dpr;
        canvas.height = rect.height * dpr;
        canvas.style.width = rect.width + 'px';
        canvas.style.height = rect.height + 'px';
        const ctx = canvas.getContext('2d');
        ctx.scale(dpr, dpr);
        return { ctx, w: rect.width, h: rect.height };
    }

    _clear(ctx, w, h, title) {
        ctx.fillStyle = '#0f2040';
        ctx.fillRect(0, 0, w, h);
        ctx.fillStyle = '#00bcd4';
        ctx.font = '11px Segoe UI, Microsoft YaHei, sans-serif';
        ctx.fillText(title, 8, 14);
    }

    drawLossCurves(history) {
        const setup = this._setupCanvas(this.lossCanvas);
        if (!setup) return;
        const { ctx, w, h } = setup;
        this._clear(ctx, w, h, '训练损失曲线');

        const pretrain = history?.pretrain || [];
        if (pretrain.length === 0) {
            ctx.fillStyle = '#8899aa';
            ctx.fillText('暂无训练数据', w / 2 - 40, h / 2);
            return;
        }

        const margin = { l: 42, r: 12, t: 24, b: 22 };
        const plotW = w - margin.l - margin.r;
        const plotH = h - margin.t - margin.b;

        const epochs = pretrain.map((d) => d.epoch);
        const trainLoss = pretrain.map((d) => d.train_loss);
        const valLoss = pretrain.map((d) => d.val_loss);
        const maxEpoch = Math.max(...epochs);
        const maxLoss = Math.max(...trainLoss, ...valLoss) * 1.05;

        ctx.strokeStyle = '#1a3a5c';
        ctx.lineWidth = 0.5;
        for (let i = 0; i <= 4; i++) {
            const y = margin.t + (plotH * i) / 4;
            ctx.beginPath();
            ctx.moveTo(margin.l, y);
            ctx.lineTo(w - margin.r, y);
            ctx.stroke();
        }

        const drawLine = (data, color) => {
            ctx.strokeStyle = color;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            data.forEach((v, i) => {
                const x = margin.l + (epochs[i] / maxEpoch) * plotW;
                const y = margin.t + plotH - (v / maxLoss) * plotH;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            });
            ctx.stroke();
        };

        drawLine(trainLoss, '#2196f3');
        drawLine(valLoss, '#ffc107');

        ctx.fillStyle = '#8899aa';
        ctx.font = '9px sans-serif';
        ctx.fillText('Train', w - 70, margin.t + 10);
        ctx.fillStyle = '#2196f3';
        ctx.fillRect(w - 82, margin.t + 4, 8, 8);
        ctx.fillStyle = '#8899aa';
        ctx.fillText('Val', w - 70, margin.t + 22);
        ctx.fillStyle = '#ffc107';
        ctx.fillRect(w - 82, margin.t + 16, 8, 8);
    }

    drawComparison(compareData) {
        const setup = this._setupCanvas(this.compareCanvas);
        if (!setup) return;
        const { ctx, w, h } = setup;
        this._clear(ctx, w, h, 'PINN vs WNTR 监测点对比');

        if (!compareData) {
            ctx.fillStyle = '#8899aa';
            ctx.fillText('运行推理后显示对比', w / 2 - 55, h / 2);
            return;
        }

        const indices = compareData.monitor_indices || [];
        const names = compareData.monitor_names || [];
        const pinn = compareData.pinn.node_heads;
        const wntr = compareData.wntr.node_heads;

        const margin = { l: 36, r: 8, t: 24, b: 28 };
        const plotW = w - margin.l - margin.r;
        const plotH = h - margin.t - margin.b;
        const n = indices.length;
        const groupW = plotW / n;
        const barW = groupW * 0.3;

        const values = indices.flatMap((i) => [pinn[i], wntr[i]]);
        const maxV = Math.max(...values) * 1.05;
        const minV = Math.min(...values) * 0.95;

        indices.forEach((idx, i) => {
            const cx = margin.l + groupW * i + groupW / 2;
            const pH = ((pinn[idx] - minV) / (maxV - minV)) * plotH;
            const wH = ((wntr[idx] - minV) / (maxV - minV)) * plotH;

            ctx.fillStyle = '#2196f3';
            ctx.fillRect(cx - barW - 2, margin.t + plotH - pH, barW, pH);
            ctx.fillStyle = '#4caf50';
            ctx.fillRect(cx + 2, margin.t + plotH - wH, barW, wH);

            ctx.fillStyle = '#8899aa';
            ctx.font = '9px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(names[i] || `N${idx}`, cx, h - 8);
        });
        ctx.textAlign = 'left';
    }

    drawErrorHeatmap(compareData) {
        const setup = this._setupCanvas(this.heatmapCanvas);
        if (!setup) return;
        const { ctx, w, h } = setup;
        this._clear(ctx, w, h, '节点水头误差分布 (%)');

        if (!compareData) {
            ctx.fillStyle = '#8899aa';
            ctx.fillText('运行推理后显示误差', w / 2 - 50, h / 2);
            return;
        }

        const errors = compareData.errors.head_rel_pct;
        const n = errors.length;
        const margin = { l: 8, r: 8, t: 24, b: 8 };
        const cellW = (w - margin.l - margin.r) / n;
        const cellH = h - margin.t - margin.b;
        const maxErr = Math.max(...errors, 0.1);

        errors.forEach((err, i) => {
            const ratio = Math.min(err / maxErr, 1);
            const r = Math.floor(255 * ratio);
            const b = Math.floor(255 * (1 - ratio));
            ctx.fillStyle = `rgb(${r}, 40, ${b})`;
            ctx.fillRect(margin.l + i * cellW, margin.t, cellW - 0.5, cellH);
        });

        ctx.fillStyle = '#e0e8f0';
        ctx.font = '9px sans-serif';
        ctx.fillText(
            `RMSE: ${compareData.errors.head_rmse_m.toFixed(3)} m`,
            margin.l + 4,
            h - 4
        );
    }

    resize() {
        this.drawLossCurves(this._lastHistory);
        this.drawComparison(this._lastCompare);
        this.drawErrorHeatmap(this._lastCompare);
    }

    update(history, compareData) {
        this._lastHistory = history;
        this._lastCompare = compareData;
        this.drawLossCurves(history);
        this.drawComparison(compareData);
        this.drawErrorHeatmap(compareData);
    }
}
