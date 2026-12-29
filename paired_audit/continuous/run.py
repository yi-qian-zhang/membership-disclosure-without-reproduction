"""Replay chromosome transfer using private continuous-window extension caches."""
import argparse
import subprocess
import sys


def jobs(stage):
    if stage in ('all', 'panels'):
        for chromosome in (22, 21):
            yield ('panel', chromosome)
    if stage in ('all', 'score'):
        for seed in ('base', 0, 1, 2):
            yield ('score', seed)
    if stage in ('all', 'compare'):
        yield ('compare',)
        yield ('validate',)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('panels', 'score', 'compare', 'all'))
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    for name, *params in jobs(args.stage):
        # Isolate probe lengths, model instances and accelerator allocations.
        cmd = [sys.executable, '-m', 'paired_audit.continuous.' + name, *map(str, params)]
        print(' '.join(cmd), flush=True)
        if not args.plan:
            subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
