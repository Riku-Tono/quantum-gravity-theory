"""Robust test with an unknown, fixed common cross-rate offset."""
import argparse
import json
import numpy as np
from scipy.stats import beta
from math import log, sqrt
from spatial import OUT, rates
from width_bound import (L, T, RHO_FREE, BAND, D_FREE, P_FREE, REPS, SEED, ALPHA,
                         grid, raw, inverse, segment, separate)


FILE = OUT/'common.json'


def unknown_common():
    """Test distance to a fixed segment in the raw mean space."""
    dist, p = D_FREE, P_FREE
    V, info = grid(dist, 15)
    r = np.r_[*rates(dist, L, T, n=16)]
    np.testing.assert_allclose(inverse(raw(r, dist=dist), dist), r, atol=1.e-14, rtol=0.)
    proof = separate(V, r, common=True)
    left, right, _, delta = segment(r)
    w = (right-left)*np.sqrt(p)

    def statistic(sample):
        dif = (sample-left)*np.sqrt(p)
        where = np.clip((dif@w)/(w@w), 0., 1.)
        return np.linalg.norm(dif-where[..., None]*w, axis=-1)

    cases = [(n, 0, c) for n in (32_000_000, 60_000_000, 75_000_000, 80_000_000)
             for c in (-BAND, 0., BAND)]
    cases += [(75_000_000, j, c) for j in (3, 8) for c in (-BAND, 0., BAND)]
    rows = []
    for i, (n, j, dc) in enumerate(cases):
        alloc = np.rint(n*p).astype(int)
        np.testing.assert_allclose(alloc, n*p, atol=1.e-8, rtol=0)
        m = raw(np.r_[*rates(dist, L, T, components=j, n=16)], dc, dist)
        rng = np.random.default_rng([SEED, 100, i])
        sample = 2*rng.binomial(alloc, (1+m)/2, (REPS, len(p)))/alloc-1
        cut = RHO_FREE-delta-sqrt(2*log(1/ALPHA)/n)
        hits = int(np.count_nonzero(statistic(sample) < cut))
        tail = .05/(2*len(cases))
        limits = [beta.ppf(tail, hits, REPS-hits+1) if hits else 0.,
                  beta.isf(tail, hits+1, REPS-hits) if hits < REPS else 1.]
        rows.append(dict(N=n, truth='DP' if j == 0 else f'GL{j}', dc=dc,
                         threshold=cut, rejects=hits, population_distance=statistic(m),
                         simultaneous_95=limits))
    return dict(D=dist.tolist(), weights=p.tolist(), band=BAND, chord_error=delta,
                raw_left=left.tolist(), raw_right=right.tolist(), grid=info,
                separation=proof, trials=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = unknown_common()
    if args.write:
        FILE.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    else:
        expected = json.loads(FILE.read_text(encoding='utf-8'))
        for key in ('raw_left', 'raw_right'):
            np.testing.assert_allclose(result[key], expected[key], atol=2.e-13, rtol=0.)
        assert [x['rejects'] for x in result['trials']] == [x['rejects'] for x in expected['trials']]
        assert result['separation']['rho'] == expected['separation']['rho']
    print(result['separation'])
    print([(x['N'], x['rejects']) for x in result['trials']])
