"""Longer LZ control for 128 sites, outside the matched CPU comparison."""

import argparse

from base import read, record, time0
from mpdo_bounds import STANDARD_STAGES, lower_bound, upper_bound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('side', choices=('lower', 'upper'))
    args = parser.parse_args()
    x, y, env, theta = read(128)
    time0()
    if args.side == 'lower':
        result = lower_bound(x, y, env, theta=theta, memory=4, sweeps=(48, 24, 16),
                             b_train=8, b_eval=(10, 11), chi=18, cap=36)
        record(side=args.side, raw=result.raw, value=result.value,
               orthogonality=result.orthogonality_error)
    else:
        result = upper_bound(x, y, env, theta=theta, stages=STANDARD_STAGES[:3])
        record(side=args.side, raw=result.raw, value=result.value,
               stages=[vars(stage) for stage in result.history])


if __name__ == '__main__':
    main()
