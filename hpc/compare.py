"""Compare the finished agents of one job, group by group.   python compare.py POOL_DIR [POOL_DIR...]"""
import json
import sys
from pathlib import Path

rows = [json.loads(p.read_text()) for d in sys.argv[1:] for p in Path(d).glob("final_*.json")]
if not rows:
    sys.exit("No finished agents yet")
rows.sort(key=lambda r: (r["group"], int(r["from"].rsplit("_", 1)[1])))
tests = [("Normal games", None)] + [(t, k) for t, k in (("Unseen models", "models"), ("Real-game conditions", "real")) if k in rows[0]]
part = lambda r, k: r if k is None else r[k]
print(f"{'':<36}" + "".join(f" | {t:^20}" for t, _ in tests))
print(f"{'Agent':<12}{'Group':<15}{'Steps':>9}" + f" | {'Peak mass':>11}{'Eaten':>9}" * len(tests))
for r in rows:
    print(f"{r['from']:<12}{r['group']:<15}{r['trained_steps'] / 1e6:>8.1f}M"
          + "".join(f" | {part(r, k)['peak_mass']:>11.0f}{part(r, k)['cells_eaten']:>9.2f}" for _, k in tests))
names = sorted({r["group"] for r in rows})
groups = [[r for r in rows if r["group"] == n] for n in names]
if len(groups) == 2 and min(map(len, groups)) >= 2:
    # Agents are the sample here, not games. Peak mass is compared on a log scale, so one huge game counts less
    mean = lambda v: sum(v) / len(v)
    var = lambda v: sum((x - mean(v)) ** 2 for x in v) / (len(v) - 1) / len(v)
    print()
    for title, k in tests:
        a, b = ([part(r, k)["score"] for r in g] for g in groups)
        diff, error = mean(b) - mean(a), (var(a) + var(b)) ** 0.5
        verdict = "too close to call" if abs(diff) < 2.5 * error else f"{names[diff > 0]} is better"
        print(f"{title}: {names[1]} compared with {names[0]}: {2.718281828 ** diff - 1:+.0%} typical peak mass "
              f"(difference {diff:+.2f} \u00b1 {error:.2f}). {verdict[0].upper() + verdict[1:]}")
