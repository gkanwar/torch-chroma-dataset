import numpy as np
import shutil
import subprocess
import sys
import tempfile
import torch
import xml.etree.ElementTree as XMLTree
from . import chroma_xml
from . import pylime

def read_seed(xml_fname):
    tree = XMLTree.parse(xml_fname)
    root = tree.getroot()
    seed = root.find('MCControl').find('RNG').find('Seed')
    assert len(seed) == 4, 'seed should have four 12-bit <elem>s'
    seeds = []
    for child in seed:
        assert child.tag == 'elem'
        seeds.append(int(child.text))
    return seeds

class ChromaDataset(torch.utils.data.IterableDataset):
    """
    Chroma MCMC for SU(N) gauge theory, wrapped in a torch Dataset for easy usage.

     - batch_size: Size of each returned batch.
     - cache_size: The ensemble cache size.
     - n_epoch: How many times to resample each ensemble before generating new data.

    Note: requires `purgaug` to be compiled for relevant Nd, Nc, and available on path.
    """
    def __init__(
            self, mcmc_kwargs, action_kwargs, batch_size, cache_size, n_epoch=1, chroma_double=True,
            Nd=4, Nc=3):
        super().__init__()
        self.tmpdir = tempfile.TemporaryDirectory()
        if 'seed' in mcmc_kwargs:
            seed = mcmc_kwargs['seed']
        else:
            seed = list(torch.randint(2**12-1, (4,)))
        L = action_kwargs['L']
        LT = action_kwargs['LT']
        # TODO: check that purgaug is compiled for these settings

        # NOTE(OV): gauge config files (ILDG format, as writen by Chroma) store
        #           the links in the order [t, z, y, x, mu, color, color];
        #           the transpose below then gives [mu, x, y, z, t, color, color]
        self.scidac_shape = (LT, *[L]*(Nd-1), Nd, Nc, Nc)
        self.transpose_axes = tuple(range(Nd, -1, -1)) + tuple(range(Nd+1, len(self.scidac_shape)))
        self.xml_kwargs = dict(
            # action params
            beta=action_kwargs['beta'], L=L, LT=LT,
            # mcmc params
            seed=seed,
            n_therm=mcmc_kwargs['n_therm'],
            n_prod=cache_size * mcmc_kwargs['n_skip'],
            n_skip=mcmc_kwargs['n_skip'],
            save_prefix=f'{self.tmpdir.name}/train_cfg'
        )
        self.last_fname = None
        self.n_epoch = n_epoch
        self.batch_size = batch_size
        self.cache_size = cache_size
        self.n_drawn = 0
        self.chroma_double = chroma_double # chroma compiled with doubles?
        self._generate_ens()

    def _generate_ens(self):
        print(f'Generating new cached ensemble of {self.cache_size} cfgs.')
        if self.last_fname is not None:
            real_last_fname = f'{self.tmpdir.name}/last_cfg.lime'
            shutil.copy(self.last_fname, real_last_fname)
            self.xml_kwargs['cfg_type'] = 'SZINQIO'
            self.xml_kwargs['cfg_file'] = real_last_fname
        else:
            self.xml_kwargs['cfg_type'] = 'WEAK_FIELD'
            self.xml_kwargs['cfg_file'] = 'dummy'
        in_xml_fname = f'{self.tmpdir.name}/purgaug.ini.xml'
        out_xml_fname = f'{self.tmpdir.name}/purgaug.out.xml'
        chroma_xml.write_ini(in_xml_fname, xml_kwargs=self.xml_kwargs)
        # invoke Chroma
        result = subprocess.run(
            ['purgaug', '-i', in_xml_fname, '-o', out_xml_fname],
            check=False, cwd=self.tmpdir.name, capture_output=True)
        if result.returncode != 0:
            print('purgaug error', file=sys.stderr)
            print('== stdout ==', file=sys.stderr)
            print(result.stdout, file=sys.stderr)
            print('== stderr ==', file=sys.stderr)
            print(result.stderr, file=sys.stderr)
            raise RuntimeError('Gauge field generation failed.')
        # log outputs for debugging
        with open(f'{self.tmpdir.name}/purgaug.stdout', 'wb') as f:
            f.write(result.stdout)
        with open(f'{self.tmpdir.name}/purgaug.stderr', 'wb') as f:
            f.write(result.stderr)
        # TODO: should we only cache subset of configs in memory?
        # TODO: map location for cached configs?
        n_cfg = self.xml_kwargs['n_prod'] // self.xml_kwargs['n_skip']
        self.ens = torch.tensor(np.stack([
            pylime.load_gauge_field(
                f'{self.tmpdir.name}/train_cfg.lime{i}',
                self.scidac_shape, double=self.chroma_double,
            ).transpose(self.transpose_axes)
            for i in range(1, n_cfg+1)
        ]))
        _mem_mb = self.ens.untyped_storage().size()/(1024*1024)
        print(f'... done (cache size {_mem_mb:.2}MB).')
        self.last_fname = f'{self.tmpdir.name}/train_cfg.lime{n_cfg}'
        # update seed
        self.xml_kwargs['seed'] = read_seed(f'{self.tmpdir.name}/train_cfg.ini.xml{n_cfg}')

    def __iter__(self):
        assert len(self.ens) == self.cache_size
        while True:
            inds = np.random.randint(len(self.ens), size=self.batch_size)
            yield self.ens[inds]
            self.n_drawn += self.batch_size
            if self.n_drawn >= self.n_epoch * self.cache_size:
                self._generate_ens()
                self.n_drawn = 0

if __name__ == '__main__':
    mcmc_kwargs = dict(n_therm=10, n_skip=2)
    action_kwargs = dict(beta=3.0, L=4, LT=4)
    dataset = ChromaDataset(
        mcmc_kwargs, action_kwargs, batch_size=16, cache_size=128, n_epoch=10)
    for i, batch in enumerate(dataset):
        print(f'Iter {i+1}: {batch.shape=}')
