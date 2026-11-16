"""Complete 5-node distance figures (all 10 edges): Enron A, Enron B, Meridian, Gulfstar, Academia.
usage: fig5.py OUT.png LABEL=result.json [LABEL=result.json ...]"""
import json
import math
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NODES = ['enron', 'enron_early', 'meridian_2001', 'gulfstar_2026', 'academic_va_2026']
NAME = {'enron': 'Enron A\nJul–Sep 2001\n(D_G-dev)', 'enron_early': 'Enron B\nFeb–Apr 2001\n(D_G-train)',
        'meridian_2001': 'Meridian', 'gulfstar_2026': 'Gulfstar', 'academic_va_2026': 'Academia'}
# Enron corners on the left, worlds on the right
POS = {'enron': (-1.0, 0.62), 'enron_early': (-1.0, -0.62), 'meridian_2001': (0.75, 0.95),
       'gulfstar_2026': (1.15, 0.0), 'academic_va_2026': (0.75, -0.95)}
COL = {'drift': '#444444', 'ea': '#2f6db5', 'eb': '#c4541b', 'sim': '#7a7a7a'}

out, specs = sys.argv[1], [a.split('=', 1) for a in sys.argv[2:]]
units = ('group', 'mailbox')
fig, axes = plt.subplots(len(specs), 2, figsize=(14, 6.2 * len(specs)), squeeze=False)
for i, (label, path) in enumerate(specs):
    d = json.load(open(path))
    for j, u in enumerate(units):
        ax = axes[i][j]
        en = d['units'][u]['sides']['structure']['energy']

        def get(a, b):
            return en.get(f'{a}|{b}') or en.get(f'{b}|{a}')
        drift = get('enron', 'enron_early')['value']
        for a_i, a in enumerate(NODES):
            for b in NODES[a_i + 1:]:
                x = get(a, b)
                kind = ('drift' if {a, b} == {'enron', 'enron_early'} else 'ea' if 'enron' in (a, b)
                        else 'eb' if 'enron_early' in (a, b) else 'sim')
                (x0, y0), (x1, y1) = POS[a], POS[b]
                lw = 3.0 if kind == 'drift' else 2.0
                ls = '--' if kind == 'drift' else '-'
                ax.plot([x0, x1], [y0, y1], color=COL[kind], lw=lw, ls=ls, alpha=0.85, zorder=1)
                t = 0.5 if kind in ('drift', 'sim') else (0.62 if kind == 'ea' else 0.38)
                if {a, b} == {'enron', 'gulfstar_2026'}:
                    t = 0.70
                if {a, b} == {'enron_early', 'gulfstar_2026'}:
                    t = 0.30
                mx, my = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                if {a, b} == {'meridian_2001', 'academic_va_2026'}:
                    mx, my = mx - 0.15, my - 0.30
                ratio = x['value'] / drift if kind != 'drift' and 'enron' in a else None
                txt = f'{x["value"]:.2f}\n[{x["ci95"][0]:.2f}, {x["ci95"][1]:.2f}]'
                if kind in ('ea', 'eb'):
                    txt += f'\n{x["value"] / drift:.1f}× drift'
                ax.text(mx, my, txt, ha='center', va='center', fontsize=8.5, color=COL[kind], zorder=3,
                        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=COL[kind], lw=0.8))
        for n in NODES:
            x, y = POS[n]
            enr = n.startswith('enron')
            ax.add_patch(plt.Circle((x, y), 0.26 if enr else 0.22, fc='#f3f3f3' if enr else 'white',
                                    ec='#222222', lw=2, zorder=4))
            ax.text(x, y, NAME[n], ha='center', va='center', fontsize=9 if enr else 10, fontweight='bold', zorder=5)
        ax.set_xlim(-1.45, 1.55)
        ax.set_ylim(-1.35, 1.35)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f'{label} — {"group / conversation" if u == "group" else "mailbox"} structure\n'
                     f'Enron drift (A–B) = {drift:.2f}', fontsize=13, fontweight='bold')
fig.text(0.5, 0.005, 'Energy distance with 95% cluster-bootstrap CI (lower = more alike). Blue: Enron A sides; '
         'orange: Enron B sides;\ndashed: Enron A–B drift; grey: between worlds. '
         'Schematic: positions and line lengths are not scaled to distances.', ha='center', fontsize=9.5)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(out, dpi=170)
print('wrote', out)
