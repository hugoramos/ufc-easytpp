# Gera fig_real_nll.png e fig_real_acc.png (dados reais, sem titulo geral) a partir do
# metrics_cache.json dos dados reais. Mesmo estilo da celula 15 do notebook
# HoTHP_validation_real_dataset.ipynb; o NHP fica fora das figuras (esta nas tabelas).
# Uso: python3 gen_real_figs.py [caminho/metrics_cache.json]
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    HERE.parent.parent / 'final-material' / 'HoTHP_validation_real_dataset' / 'metrics_cache.json'
M = json.load(open(CACHE))

PANELS = [('taxi__raw', 'Taxi'), ('amazon__raw', 'Amazon'), ('stackoverflow__raw', 'Stackoverflow'),
          ('retweet__raw', 'Retweet (raw)'), ('retweet__norm', 'Retweet (normalized)')]
MODELS = ['THP', 'RoTHP', 'ALiTHP', 'HoTHP']
CORES = {'NHP': '#55A868', 'THP': '#8172B2', 'RoTHP': '#4C72B0', 'ALiTHP': '#DD8452', 'HoTHP': '#C44E52'}
FACTORS = ['1', '2', '5']


def plot(met, ylabel, marker, fname):
    ncol = 3
    nrow = int(np.ceil(len(PANELS) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.5 * ncol, 4.2 * nrow), squeeze=False)
    for idx, (key, label) in enumerate(PANELS):
        ax = axes[idx // ncol][idx % ncol]
        x = np.arange(len(FACTORS))
        big = False
        for m in MODELS:
            seeds = M.get(key, {}).get(m, {})
            if not seeds:
                continue
            vals = [[seeds[s][f][met] for s in seeds if f in seeds[s]] for f in FACTORS]
            means = np.array([np.mean(v) if v else np.nan for v in vals])
            stds = np.array([np.std(v) if v else np.nan for v in vals])
            ax.plot(x, means, marker, color=CORES[m], lw=2, ms=7, label=m)
            ax.fill_between(x, means - stds, means + stds, color=CORES[m], alpha=0.15)
            if np.nanmax(np.abs(means)) > 100:
                big = True
        if big and met != 'acc':
            ax.set_yscale('symlog')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{f}x' for f in FACTORS])
        ax.set_title(label, fontweight='bold', fontsize=10)
        ax.set_xlabel('Extrapolation factor')
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    for j in range(len(PANELS), nrow * ncol):
        axes[j // ncol][j % ncol].axis('off')
    plt.tight_layout()
    plt.savefig(HERE / fname, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('salvo:', HERE / fname)


plot('nll', 'NLL (nats)', 'o-', 'fig_real_nll.png')
plot('acc', 'Accuracy', '^-', 'fig_real_acc.png')
