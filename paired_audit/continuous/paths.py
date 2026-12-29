"""Keep score caches and carrier keys in the private workspace."""
from ..extension_run import workspace

EXT = workspace()
WORK = EXT / 'continuous'
WORK.mkdir(mode=0o700, exist_ok=True)
TABLE = EXT.parent / 'tables' / 'continuous' / 'aggregate.json'
PANEL = EXT / '22_natural.npz'
