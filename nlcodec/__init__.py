"""nlcodec — fast BPE tokenizer with C++ backend."""

__version__ = '0.6.0'

import logging
log = logging.getLogger("nlcodec")
logging.basicConfig(
    level=logging.INFO, datefmt='%m-%d %H:%M:%S',
    format='[%(asctime)s] p%(process)s {%(module)s:%(lineno)d} %(levelname)s - %(message)s')

__epilog__ = f'nlcodec v{__version__} — https://github.com/isi-nlp/nlcodec'

from _nlcodec_cpp import (
    Tokenizer,
    train_bpe,
    train_bpe_from_lines,
    learn_bpe_from_file,
    learn_bpe_from_lines,
)

# Convenience alias for legacy code that calls nlcodec.load_scheme
def load_scheme(path):
    """Load a tokenizer from file. Returns a Tokenizer object."""
    return Tokenizer.from_file(str(path))

__all__ = [
    'Tokenizer',
    'train_bpe',
    'train_bpe_from_lines',
    'learn_bpe_from_file',
    'learn_bpe_from_lines',
    'load_scheme',
    'log',
]
