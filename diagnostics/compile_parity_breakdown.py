"""Explain why compiled runtime-selection candidates failed gradient agreement.

Read-only, CPU-only. Run from the campaign root on the ICE login node:

    .venv-ice/bin/python diagnostics/compile_parity_breakdown.py \
        runs/ice-speed/efficiency-f71129bf453f runs/20b

It compares matched pairs from runtime-a1-*.json so each row isolates one change:
  eager noise:  no-recompute-2 vs baseline, loss-1024 vs no-recompute-2
  compile only: compile-first vs baseline (both core/8),
                compile-no-recompute-2 vs loss-1024 (both none/2/chunk 1024)
Parameter names come from building the model on the meta device; the
checkpoint is memory-mapped only to read its model_config.
"""
import json
import sys
from pathlib import Path

import numpy as np

PAIRS = [
    ('eager noise', 'no-recompute-2', 'baseline'),
    ('eager noise', 'loss-1024', 'no-recompute-2'),
    ('compile only', 'compile-first', 'baseline'),
    ('compile only', 'compile-no-recompute-2', 'loss-1024'),
]


def parameter_layout(output):
    """Return [(name, numel)] in model.parameters() order, or None."""
    try:
        import torch
        sys.path.insert(0, str(Path.cwd()))
        from training20b.model import TrainingModel
        from training20b.reference.config import ModelConfig
        receipt = json.loads((output / 'latest.json').read_text())
        saved = torch.load(output / receipt['filename'], mmap=True, map_location='cpu', weights_only=False)
        config = ModelConfig.from_dict(saved.get('model_config') or saved['config']['model'])
        del saved
        with torch.device('meta'):
            model = TrainingModel(config, initialize=False)
        return [(name, p.numel()) for name, p in model.named_parameters()]
    except Exception as exc:  # names are a convenience; indices still work
        print(f'(parameter names unavailable: {type(exc).__name__}: {exc})')
        return None


def compare(reference, candidate, layout):
    rows = []
    for ref, cand in zip(reference['measurements'][:3], candidate['measurements'][:3]):
        rn = np.asarray(ref['signature']['norms'])
        cn = np.asarray(cand['signature']['norms'])
        norm_rel = np.abs(rn - cn) / np.maximum(rn, 1e-3)
        rs = np.asarray(ref['signature']['samples'])
        cs = np.asarray(cand['signature']['samples'])
        total = np.linalg.norm(rs)
        contributions = None
        if layout is not None:
            counts = [min(128, len(range(0, n, max(1, n // 128)))) for _, n in layout]
            if sum(counts) == len(rs):
                edges = np.cumsum([0] + counts)
                diff2 = (cs - rs) ** 2
                contributions = np.array([diff2[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])
        rows.append({'depth': cand['depth'], 'sampled_rel': float(np.linalg.norm(cs - rs) / max(total, 1e-6)),
                     'norm_rel': norm_rel, 'ref_norms': rn, 'contrib': contributions,
                     'loss_abs': abs(ref['loss'] - cand['loss'])})
    return rows


def label(index, layout):
    return f'{layout[index][0]} ({layout[index][1]:,})' if layout else f'param[{index}]'


def main():
    work, output = Path(sys.argv[1]), Path(sys.argv[2])
    results = {p.stem.split('-', 2)[2]: json.loads(p.read_text()) for p in sorted(work.glob('runtime-a1-*.json'))}
    layout = parameter_layout(output)
    for kind, name, ref in PAIRS:
        if name not in results or ref not in results:
            print(f'\n[{kind}] {name} vs {ref}: missing result file'); continue
        print(f'\n[{kind}] {name} vs {ref}')
        for row in compare(results[ref], results[name], layout):
            nr = row['norm_rel']
            top = np.argsort(nr)[::-1][:3]
            print(f"  R={row['depth']:>2}  sampled {100*row['sampled_rel']:.2f}%  max param-norm "
                  f"{100*nr.max():.2f}%  median param-norm {100*np.median(nr):.3f}%  loss {row['loss_abs']:.1e}")
            for i in top:
                print(f"      norm  {100*nr[i]:5.2f}%  grad-norm {row['ref_norms'][i]:.2e}  {label(i, layout)}")
            if row['contrib'] is not None:
                share = row['contrib'] / max(row['contrib'].sum(), 1e-30)
                for i in np.argsort(share)[::-1][:3]:
                    print(f"      share {100*share[i]:5.1f}% of sampled error  {label(i, layout)}")


if __name__ == '__main__':
    main()
