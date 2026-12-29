# Gera as linhas LaTeX das tabelas de dados reais (NLL, acuracia, RMSE, ablacao do
# Retweet normalizado) e a tabela de p-valores do Wilcoxon, a partir do metrics_cache.json.
#
# Uso: python3 gen_tabelas_reais.py [metrics_cache.json] [--seeds 42,142,242]
# Convencoes (iguais as do capitulo de resultados):
#   - media +- desvio padrao populacional (ddof=0), 3 casas;
#   - negrito no melhor e sublinhado no segundo, por bloco de dataset e coluna
#     (empate na 3a casa com o segundo tambem e sublinhado);
#   - Wilcoxon pareado por seed, unilateral: wilcoxon(HoTHP, base, alternative='less').
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

args = sys.argv[1:]
seeds_filter = None
if '--seeds' in args:
    i = args.index('--seeds'); seeds_filter = args[i + 1].split(','); del args[i:i + 2]
CACHE = Path(args[0]) if args else Path(__file__).with_name('metrics_cache.json')
M = json.load(open(CACHE))

FACTORS = ['1', '2', '5']
ORDER = ['THP', 'RoTHP', 'ALiTHP', 'HoTHP', 'NHP']
MAIN = [('taxi__raw', 'Taxi'), ('amazon__raw', 'Amazon'), ('stackoverflow__raw', 'Stackoverflow')]


def vals(dv, model, f, metric):
    d = M.get(dv, {}).get(model, {})
    ss = [s for s in d if (seeds_filter is None or s in seeds_filter) and f in d[s]]
    return {s: d[s][f][metric] for s in ss}


def stats(dv, model, f, metric):
    v = np.array(list(vals(dv, model, f, metric).values()), dtype=float)
    return (v.mean(), v.std(ddof=0), len(v)) if len(v) else None


def block(dv, label, metric, cols, higher=False):
    models = [m for m in ORDER if m in M.get(dv, {})]
    cell = {}
    for f in cols:
        st = {m: stats(dv, m, f, metric) for m in models}
        ok = [m for m in models if st[m] is not None]
        rank = sorted(ok, key=lambda m: -st[m][0] if higher else st[m][0])
        second = f'{st[rank[1]][0]:.3f}' if len(rank) > 1 else None
        for m in models:
            if st[m] is None:
                cell[m, f] = '---'; continue
            txt = f'{st[m][0]:.3f} \\pm {st[m][1]:.3f}'
            if m == rank[0]:
                txt = f'\\mathbf{{{txt}}}'
            elif f'{st[m][0]:.3f}' == second:
                txt = f'\\underline{{{txt}}}'
            cell[m, f] = f'${txt}$'
    ns = {m: {stats(dv, m, f, metric)[2] for f in cols if stats(dv, m, f, metric)} for m in models}
    out = [f'\\multirow{{{len(models)}}}{{*}}{{{label}}}']
    for m in models:
        out.append(f'    & {m:<6} & ' + ' & '.join(cell[m, f] for f in cols) + ' \\\\'
                   + f'   % N={sorted(ns[m])}')
    return '\n'.join(out)


for metric, higher in [('nll', False), ('acc', True), ('rmse', False)]:
    print(f'%%%%%%%% {metric.upper()} %%%%%%%%')
    print('\n\\midrule\n'.join(block(dv, lab, metric, FACTORS, higher) for dv, lab in MAIN))
    print()

print('%%%%%%%% RETWEET NORMALIZADO (NLL 1x/2x/5x, Acc 5x) %%%%%%%%')
dv = 'retweet__norm'
nll = block(dv, 'Normalized', 'nll', FACTORS).split('\n')
acc = block(dv, 'Normalized', 'acc', ['5'], higher=True).split('\n')
print(nll[0])
for a, b in zip(nll[1:], acc[1:]):
    print(a.split(' \\\\')[0] + ' & ' + b.split(' & ')[-1].split(' \\\\')[0] + ' \\\\' + a.split('\\\\')[1])
print()

print('%%%%%%%% WILCOXON NLL: HoTHP vs base (delta = media(HoTHP - base); p unilateral) %%%%%%%%')
for dv, lab in MAIN + [('retweet__norm', 'Retweet (norm)')]:
    for f in FACTORS:
        row = []
        for b in ['NHP', 'THP', 'RoTHP', 'ALiTHP']:
            h, o = vals(dv, 'HoTHP', f, 'nll'), vals(dv, b, f, 'nll')
            common = sorted(set(h) & set(o), key=int)
            if len(common) < 2:
                row.append('--- & ---'); continue
            x = np.array([h[s] for s in common]); y = np.array([o[s] for s in common])
            p = wilcoxon(x, y, alternative='less').pvalue
            row.append(f'${(x - y).mean():+.3f}$ & ${p:.3f}$ (N={len(common)})')
        print(f'{lab} {f}x: ' + ' | '.join(row))

print()
print('%%%%%%%% TABELA LaTeX tab:pvalues-reais (corpo; mesmo formato da tab:pvalues-sinteticos) %%%%%%%%')
for k, (dv, lab) in enumerate(MAIN):
    if k:
        print('\\midrule')
    print('\\multirow{3}{*}{%s}' % lab)
    for f in FACTORS:
        cells, ns = [], set()
        for b in ['NHP', 'THP', 'RoTHP', 'ALiTHP']:
            h, o = vals(dv, 'HoTHP', f, 'nll'), vals(dv, b, f, 'nll')
            common = sorted(set(h) & set(o), key=int)
            if len(common) < 2:
                cells.append('--- & ---'); continue
            x = np.array([h[s] for s in common]); y = np.array([o[s] for s in common])
            p = wilcoxon(x, y, alternative='less').pvalue
            cells.append(f'${(x - y).mean():+.3f}$ & ${p:.3f}$'); ns.add(len(common))
        print(f'    & ${f}\\times$ & ' + ' & '.join(cells) + ' \\\\   % N=' + str(sorted(ns)))
