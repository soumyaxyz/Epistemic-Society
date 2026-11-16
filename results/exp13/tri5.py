"""5-point table: Enron A (D_G-dev, Jul-Sep 2001), Enron B (D_G-train, Feb-Apr 2001), Meridian, Gulfstar, Academia.
All 10 sides, structure energy distance with 95% CI, per unit; then the triangle seen from each Enron corner."""
import json
import sys

N = {'enron': 'EA', 'enron_early': 'EB', 'meridian_2001': 'M', 'gulfstar_2026': 'G', 'academic_va_2026': 'A'}
ORDER = list(N)
for path in sys.argv[1:]:
    d = json.load(open(path))
    print(f'#### {path.split("/")[-1]}')
    for u in ('mailbox', 'group'):
        en = d['units'][u]['sides']['structure']['energy']

        def get(a, b):
            return en.get(f'{a}|{b}') or en.get(f'{b}|{a}')
        print(f'## {u}')
        print('      ' + ''.join(f'{N[b]:>20s}' for b in ORDER))
        for a in ORDER:
            cells = []
            for b in ORDER:
                if a == b:
                    cells.append(f'{"-":>20s}')
                else:
                    x = get(a, b)
                    cells.append(f'{x["value"]:6.2f} [{x["ci95"][0]:.2f},{x["ci95"][1]:.2f}]'.rjust(20))
            print(f'  {N[a]:4s}' + ''.join(cells))
        for e in ('enron', 'enron_early'):
            other = 'enron_early' if e == 'enron' else 'enron'
            v = lambda b: get(e, b)['value']
            print(f'  from {N[e]}: drift {N[e]}-{N[other]} {v(other):.2f} | {N[e]}-M {v("meridian_2001"):.2f}  '
                  f'{N[e]}-G {v("gulfstar_2026"):.2f}  {N[e]}-A {v("academic_va_2026"):.2f} | '
                  f'M-G {get("meridian_2001", "gulfstar_2026")["value"]:.2f}  M-A {get("meridian_2001", "academic_va_2026")["value"]:.2f}  '
                  f'G-A {get("gulfstar_2026", "academic_va_2026")["value"]:.2f}')
