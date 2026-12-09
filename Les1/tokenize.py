import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nlp import (
    load_text,
    train_bpe,
    save_encoding,
    load_encoding,
    apply_bpe,
    save_tokens,
    load_tokens,
    decode_bpe
)


def train_command(args):
    """Leert een BPE-encoding en slaat deze op."""
    text = load_text(args.input)
    merges = train_bpe(
        text,
        num_tokens=args.num_tokens,
        min_frequency=args.min_frequency
    )
    save_encoding(merges, args.output)

    print(f"Encoding opgeslagen in: {args.output}")
    print(f"Aantal samenvoegregels: {len(merges)}")


def encode_command(args):
    """Past een bestaande BPE-encoding toe op een tekst."""
    text = load_text(args.input)
    merges = load_encoding(args.encoding)

    tokens = apply_bpe(text, merges)
    save_tokens(tokens, args.output)

    print(f"Tokens opgeslagen in: {args.output}")
    print(f"Aantal tokens: {len(tokens)}")


def decode_command(args):
    """Zet een tokenbestand terug naar leesbare tekst."""
    tokens = load_tokens(args.input)

    # De encoding wordt ingelezen zodat het bijbehorende
    # encodingbestand ook bij het decodeercommando hoort.
    merges = load_encoding(args.encoding)

    text = decode_bpe(tokens)
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write(text)

    print(f"Tekst opgeslagen in: {args.output}")


def main():
    parser = argparse.ArgumentParser(
        description="Train, encode en decode tekst met BPE."
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )
    # Train-commando
    train_parser = subparsers.add_parser(
        "train",
        help="Leer een nieuwe BPE-encoding."
    )
    train_parser.add_argument("input", help="Het invoerbestand (.txt)")
    train_parser.add_argument("-o", "--output", required=True,
                              help="Het uitvoerbestand (.enc)")
    train_parser.add_argument("--num-tokens", type=int, default=100,
                              help="Gewenst aantal verschillende tokens")
    train_parser.add_argument("--min-frequency", type=int, default=2,
                              help="Minimale frequentie van een paar")
    train_parser.set_defaults(func=train_command)

    # Encode-commando
    encode_parser = subparsers.add_parser(
        "encode",
        help="Pas een bestaande encoding toe."
    )
    encode_parser.add_argument("input", help="Het invoerbestand (.txt)")
    encode_parser.add_argument("encoding", help="Het encodingbestand (.enc)")
    encode_parser.add_argument("-o", "--output", required=True,
                               help="Het uitvoerbestand (.tok)")
    encode_parser.set_defaults(func=encode_command)

    # Decode-commando
    decode_parser = subparsers.add_parser(
        "decode",
        help="Decodeer een tokenbestand."
    )
    decode_parser.add_argument("input", help="Het invoerbestand (.tok)")
    decode_parser.add_argument("encoding", help="Het encodingbestand (.enc)")
    decode_parser.add_argument("-o", "--output", required=True,
                               help="Het uitvoerbestand (.txt)")
    decode_parser.set_defaults(func=decode_command)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()