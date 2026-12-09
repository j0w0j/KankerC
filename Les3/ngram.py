#!/usr/bin/env python3
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from nlp import bigram, load_text, save_tokens, trigram, unigram


def parse_args():
    parser = argparse.ArgumentParser(
        prog="ngram",
        description="Train een n-gram model (n = 1, 2 of 3) op *.tok bestanden en genereer nieuwe tokenreeksen.",
    )

    parser.add_argument(
        "tok_files",
        nargs="*",
        help="Een of meerdere *.tok invoerbestanden om op te trainen.",
    )
    parser.add_argument(
        "-n",
        type=int,
        default=2,
        help="De waarde van n: 1 (unigram), 2 (bigram) of 3 (trigram) (standaard: 2).",
    )
    parser.add_argument(
        "-l",
        "--length",
        type=int,
        default=100,S
        help="Aantal te genereren tokens (standaard: 100).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="generated.tok",
        help="Naam van het nieuwe *.tok uitvoerbestand (standaard: generated.tok).",
    )

    return parser.parse_args()


def build_transitions(tokens, n):
    """Koppelt elke context van (n - 1) tokens aan {next_token: count} met unigram, bigram of trigram."""
    transitions = {}

    if n == 1:
        transitions[()] = unigram(tokens)
    elif n == 2:
        for (first_token, second_token), count in bigram(tokens).items():
            transitions.setdefault((first_token,), {})[second_token] = count
    elif n == 3:
        for (first_token, second_token, third_token), count in trigram(tokens).items():
            transitions.setdefault((first_token, second_token), {})[third_token] = count
    else:
        raise ValueError("Alleen n = 1, 2 of 3 wordt ondersteund.")

    return transitions


def pick_next_token(transitions, context, all_tokens):
    """Trekt een volgend token op basis van frequentie, met terugval naar kortere contexten."""
    for length in range(len(context), -1, -1):
        sub_context = context[-length:] if length > 0 else ()
        if sub_context in transitions and transitions[sub_context]:
            candidates = transitions[sub_context]
            choices = list(candidates.keys())
            weights = list(candidates.values())
            return random.choices(choices, weights=weights, k=1)[0]

    return random.choice(all_tokens)


def generate_sequence(tokens, n, length):
    """Genereert `length` tokens vanaf een willekeurig startpunt."""
    if length <= 0:
        return []
    if len(tokens) < n:
        raise ValueError(f"Te weinig tokens ({len(tokens)}) om een {n}-gram model te trainen.")

    transitions = build_transitions(tokens, n)

    if n == 1:
        sequence = [pick_next_token(transitions, (), tokens)]
    else:
        sequence = list(random.choice(list(transitions.keys())))[:length]

    while len(sequence) < length:
        context = tuple(sequence[-(n - 1) :]) if n > 1 else ()
        next_token = pick_next_token(transitions, context, tokens)
        sequence.append(next_token)

    return sequence[:length]


def main():
    args = parse_args()

    if args.n not in {1, 2, 3}:
        print("Fout: n moet 1, 2 of 3 zijn.", file=sys.stderr)
        sys.exit(1)

    if not args.tok_files:
        print(
            "Geen *.tok invoerbestand opgegeven. Gebruik 'ngram --help' voor gebruiksinformatie.",
            file=sys.stderr,
        )
        sys.exit(1)

    tokens = []
    for filepath in args.tok_files:
        path = Path(filepath)
        if not path.exists():
            print(f"Fout: bestand '{filepath}' bestaat niet.", file=sys.stderr)
            sys.exit(1)
        raw = load_text(path)
        try:
            tokens.extend(json.loads(raw))
        except json.JSONDecodeError:
            tokens.extend(raw.split())

    try:
        generated = generate_sequence(tokens, args.n, args.length)
        save_tokens(generated, args.output)
        print(f"{len(generated)} tokens weggeschreven naar '{args.output}'.")
    except ValueError as exc:
        print(f"Fout: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()