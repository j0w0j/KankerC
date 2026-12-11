#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
import nlp


def parse_args():
    parser = argparse.ArgumentParser(
        prog="bagofwords",
        description="Zet txt-bestanden om naar .bow bestanden.",
    )
    parser.add_argument("files", nargs="+", help="Een of meer .txt bestanden.")
    parser.add_argument(
        "-e",
        "--encoding",
        choices=["multi-hot", "frequency", "tfidf"],
        default="frequency",
        help="Keuze uit: multi-hot, frequency of tfidf.",
    )
    parser.add_argument(
        "-m",
        "--merges",
        type=int,
        default=20,
        help="Aantal BPE merges.",
    )
    parser.add_argument(
        "-f",
        "--min-freq",
        type=int,
        default=2,
        help="Minimale frequentie voor BPE.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    docs_per_file = nlp.load_multiple_files(*args.files)

    all_docs = []
    for docs in docs_per_file.values():
        all_docs.extend(docs)

    if not all_docs:
        raise ValueError("Geen documenten gevonden.")

    merges = nlp.train_bpe(
        "\n".join(all_docs),
        num_merges=args.merges,
        min_frequency=args.min_freq,
    )

    tokenized_per_file = {}
    all_tokenized_docs = []
    for filepath, docs in docs_per_file.items():
        tok_docs = [nlp.apply_bpe(doc, merges) for doc in docs]
        tokenized_per_file[filepath] = tok_docs
        all_tokenized_docs.extend(tok_docs)

    vocab = nlp.build_vocab(all_tokenized_docs)
    idf = nlp.compute_idf(all_tokenized_docs, vocab) if args.encoding == "tfidf" else None

    suffix_map = {
        "multi-hot": ".mh.bow",
        "frequency": ".freq.bow",
        "tfidf": ".tfidf.bow",
    }

    output_dir = Path(__file__).resolve().parent.parent / "Output"
    output_dir.mkdir(exist_ok=True)

    for filepath, tok_docs in tokenized_per_file.items():
        vectors = nlp.encode_documents(tok_docs, vocab, mode=args.encoding, idf=idf)
        stem = Path(filepath).stem
        out_path = output_dir / f"{stem}{suffix_map[args.encoding]}"
        payload = {
            "encoding": args.encoding,
            "vocab": vocab,
            "vectors": vectors,
        }
        nlp.save_bow_file(out_path, payload)
        print("Klaar:", out_path)


if __name__ == "__main__":
    main()