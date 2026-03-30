#!/usr/bin/env python3
"""nlcodec CLI — train, encode, decode BPE tokenizers."""

import argparse
import sys

import nlcodec


def cmd_train(args):
    tok = nlcodec.train_bpe(
        args.input,
        vocab_size=args.vocab_size,
        min_freq=args.min_freq,
        min_co_ev=args.min_co_ev,
        char_coverage=args.char_coverage,
    )
    tok.save(args.output)
    print(f"Trained {tok.vocab_size()} types → {args.output}", file=sys.stderr)


def cmd_encode(args):
    tok = nlcodec.Tokenizer.from_file(args.model)
    for line in sys.stdin:
        line = line.rstrip('\n')
        if args.ids:
            ids = tok.encode(line)
            print(' '.join(str(i) for i in ids))
        else:
            pieces = tok.encode_str(line)
            print(' '.join(pieces))


def cmd_decode(args):
    tok = nlcodec.Tokenizer.from_file(args.model)
    for line in sys.stdin:
        tokens = line.rstrip('\n').split()
        if args.ids:
            ids = [int(t) for t in tokens]
            print(tok.decode(ids))
        else:
            print(tok.decode_str(tokens))


def main():
    p = argparse.ArgumentParser(prog='nlcodec', description='BPE tokenizer')
    p.add_argument('-V', '--version', action='version', version=f'%(prog)s {nlcodec.__version__}')
    sub = p.add_subparsers(dest='command')

    # train
    t = sub.add_parser('train', help='Train a BPE tokenizer')
    t.add_argument('input', help='Input text file')
    t.add_argument('output', help='Output model file (.tsv, .json, .json.gz)')
    t.add_argument('-vs', '--vocab-size', type=int, default=32000)
    t.add_argument('-mf', '--min-freq', type=int, default=1)
    t.add_argument('-mce', '--min-co-ev', type=int, default=1)
    t.add_argument('-cc', '--char-coverage', type=float, default=0.9995)

    # encode
    e = sub.add_parser('encode', help='Encode text from stdin')
    e.add_argument('model', help='Model file')
    e.add_argument('--ids', action='store_true', help='Output token IDs')

    # decode
    d = sub.add_parser('decode', help='Decode tokens from stdin')
    d.add_argument('model', help='Model file')
    d.add_argument('--ids', action='store_true', help='Input is token IDs')

    args = p.parse_args()
    if args.command == 'train':
        cmd_train(args)
    elif args.command == 'encode':
        cmd_encode(args)
    elif args.command == 'decode':
        cmd_decode(args)
    else:
        p.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
