"""Gera fig_ablacao_retweet_norm.png: NLL no Retweet normalizado, 1x e 5x, modelos Transformer.

Uso: python3 gen_ablacao_retweet.py [metrics_cache.json]
Le o cache real (M[dataset__variant][model][seed][factor] = {nll, rmse, acc}).
Barras = media, pontos = seeds individuais (sem barra de erro: no 5x a escala e symlog).
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, '..', '..', 'final-material', 'HoTHP_validation_real_dataset', 'metrics_cache.json')
MODELS = ['THP', 'RoTHP', 'ALiTHP', 'HoTHP']
COLORS = {'THP': '#8172B2', 'RoTHP': '#4C72B0', 'ALiTHP': '#DD8452', 'HoTHP': '#C44E52'}

M = json.load(open(CACHE))['retweet__norm']

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, f in zip(axes, ['1', '5']):
    for i, m in enumerate(MODELS):
        v = np.array([s[f]['nll'] for s in M.get(m, {}).values() if f in s])
        if len(v) == 0:
            continue
        ax.bar(i, v.mean(), width=0.6, color=COLORS[m], alpha=0.75, edgecolor=COLORS[m])
        jit = np.linspace(-0.15, 0.15, len(v)) if len(v) > 1 else np.zeros(1)
        ax.scatter(i + jit, v, s=12, color='black', zorder=3)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(MODELS)
    ax.axhline(0, color='gray', lw=0.6)
    ax.set_title(f'Retweet (normalized), {f}$\\times$', fontweight='bold')
    ax.set_ylabel('NLL (lower is better)')
    ax.grid(axis='y', alpha=0.3)
    if f == '5':
        ax.set_yscale('symlog', linthresh=1)

fig.tight_layout()
out = os.path.join(HERE, 'fig_ablacao_retweet_norm.png')
fig.savefig(out, dpi=200)
print('salvo', out)
