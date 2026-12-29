"""Score only chr21 calibration records using the existing chr22 fits."""
import sys

import numpy as np
import torch

from .paths import EXT, PANEL, WORK
from ..evaluation import cache_losses
from ..layout import read, sha
from ..training import bpe


def evaluate(seed):
    assert seed in ('base', '0', '1', '2')
    assert torch.cuda.device_count() == 1
    external = WORK / 'external.npy'
    w = np.load(external)
    assert w.shape == (3000, 288)
    panel, ext = sha(PANEL), sha(external)
    model, voc = bpe.load_model('cuda:0', False)
    for epoch in ([0] if seed == 'base' else [50, 150, 15, 80]):
        run = EXT / ('22_natural_B' + ('0' if epoch == 0 else seed))
        weight = 'base'
        if epoch:
            ck = run / f'ep{epoch}.pt'
            weight = sha(ck)
            model.load_state_dict(torch.load(ck, map_location='cpu'))
        name = f's{seed}_e{epoch}'
        src = run / (f'{epoch}natural' if epoch else 'basenatural')
        assert read(src / 'identity.json') == dict(weights=weight, panel=panel, cal=panel)
        model.eval()
        values = cache_losses(model, voc, w, np.full(len(w), 96), 'cuda:0', WORK / name,
                              dict(weights=weight, panel=panel, cal=ext))
        assert values.shape == (3000,) and np.isfinite(values).all()
        np.save(WORK / (name + '.npy'), values)
        print('Completed', name, len(values), flush=True)


if __name__ == '__main__':
    evaluate(sys.argv[1])
