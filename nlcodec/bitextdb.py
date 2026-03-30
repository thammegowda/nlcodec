#!/usr/bin/env python
"""
nlcodec.bitextdb — bitext database builder (requires pyspark).

This module is retained for backward compatibility.
The full implementation is in archive/nlcodec_py/bitextdb.py.
Install pyspark and use the archived version for spark-based bitext DB creation.
"""


def main(args=None):
    raise RuntimeError(
        "nlcodec.bitextdb requires pyspark and the legacy Python backend. "
        "See archive/nlcodec_py/bitextdb.py for the full implementation."
    )


if __name__ == '__main__':
    main()
