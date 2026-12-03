import struct
import numpy as np
import sys

def load_gauge_field(fname, shape, verbose=False, double=False):
    with open(fname, 'rb') as f:
        data = f.read()
    offset = 0
    dtype = '>c16' if double else '>c8'
    while offset < len(data):
        magic, version, flags, length, content_type = (
            struct.unpack_from('>IH2sQ128s', data, offset=offset))
        if verbose:
            print(f'LIME magic {magic:08x}')
            print(f'... version {version}')
            print(f'... msg begin {(flags[0] >> 7) & 1}')
            print(f'... msg end {(flags[0] >> 6) & 1}')
            print(f'... data len {length}')
            print(f'... content type {content_type}')
        assert magic == 0x456789ab, 'wrong magic for LIME file'
        if content_type.rstrip(b'\x00') == b'ildg-binary-data':
            return (
                np.copy(np.frombuffer(
                    data, offset=offset+144, count=length, dtype=np.uint8))
            ).view(dtype).reshape(shape).astype(np.complex64)
        offset += 144 # header
        offset += length # data
        offset += -offset % 8 # pad to 64-bit alignment


def load_config(
    fname: str,
    L: int,
    LT: int,
    Nd: int = 4,
    Nc: int = 3,
    double: bool = False,
) -> np.ndarray:
    """Loads an ILDG gauge config as an array with our conventional shape.

    ILDG files (as written by Chroma) store gauge links with dimensions in the
    order `[t, z, y, x, mu, color, color]`. This function reads them in that
    order, and then transposes them to `[mu, x, y, z, t, color, color]`.

    Args:
        fname (str): Name of file where configurations are stored
        L (int): Lattice extent along spatial (`x`, `y`, `z`) dimension(s)
        LT (int): Lattice extent along temporal (`t`) dimension
        Nd (int): Number of spacetime dimensions. Default: `4`
        Nc (int): Number of colors (:math:`N` in SU(:math:`N`)). Default: `3`
        double (bool): Whether the file stores in double prec. Default: `False`

    Returns:
        np.ndarray: `complex64` array of shape `[Nd, L, ..., L, LT, Nc, Nc]`
    """
    shape = (LT, *[L]*(Nd-1), Nd, Nc, Nc)
    axes = tuple(range(Nd, -1, -1)) + (Nd+1, Nd+2)
    return load_gauge_field(fname, shape, double=double).transpose(axes)


def adjoint(x):
    return x.conj().swapaxes(-1, -2)
def trace(x):
    return np.einsum('...ii->...', x)

### Basic test
if __name__ == '__main__':
    # L = 4
    L = 8
    Nd = 4
    V = L**Nd
    Nc = 3
    shape = (*[L]*Nd, Nd, Nc, Nc)
    cfg = load_gauge_field(sys.argv[1], shape)
    transpose_axes = tuple(range(Nd, -1, -1)) + tuple(range(Nd+1, len(shape)))
    cfg = cfg.transpose(transpose_axes)
    print(cfg)
    print(f'{cfg.shape=}')
    u0 = cfg[0]
    u1 = cfg[1]
    p = u0 @ np.roll(u1, -1, axis=0) @ np.roll(adjoint(u0), -1, axis=1) @ adjoint(u1)
    trp = trace(p)
    print(np.mean(trp)/Nc)
