# Gera fig_convergencia.{png,pdf}: NLL de validacao por epoca (media +/- desvio entre seeds).
# Mesmo estilo da celula 17 do notebook HoTHP_validation_real_dataset.ipynb, agora com o ALiTHP
# e todas as seeds. So entram treinos completos (100 epocas).
# Uso: python3 gen_convergencia.py [caminho/curvas_validacao.json]
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    HERE / 'curvas_validacao.json'
C = json.load(open(SRC))
PANELS = [('amazon__raw', 'Amazon', 5), ('stackoverflow__raw', 'Stackoverflow', 5),
          ('taxi__raw', 'Taxi', 10), ('retweet__norm', 'Retweet (norm)', 10)]
CORES = {'THP': '#8172B2', 'RoTHP': '#4C72B0', 'ALiTHP': '#DD8452', 'HoTHP': '#C44E52'}

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, (key, label, skip) in zip(axes.ravel(), PANELS):
    for m, cor in CORES.items():
        a = np.array([c for c in C[key][m].values() if len(c) == 100])
        mu, sd, ep = a.mean(0), a.std(0), np.arange(skip, 100)
        ax.plot(ep, mu[skip:], color=cor, lw=1.5, label=m)
        ax.fill_between(ep, (mu - sd)[skip:], (mu + sd)[skip:], color=cor, alpha=0.15)
        print(f'{label:15s}{m:7s} n={len(a):2d}', ' '.join(f'@{e}: {mu[e]:.3f}±{sd[e]:.3f}' for e in (10, 20, 30, 50, 60, 80, 99)))
    ax.set_xlabel('Epoch'); ax.set_ylabel('NLL (valid)')
    ax.set_title(f'{label} (epoch {skip}+)', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
for ext in ('png', 'pdf'):
    plt.savefig(HERE / f'fig_convergencia.{ext}', dpi=300, bbox_inches='tight')
