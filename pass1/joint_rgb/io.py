import hashlib
from pathlib import Path
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_npz(path):
    if Path(path).suffix!='.npz':raise ValueError('explicit NPZ artifact required')
    with np.load(path,allow_pickle=False) as z:return dict(z)
