
import argparse
import sys
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neural_network import MLPClassifier

sys.path.append(str(Path(__file__).resolve().parent.parent))
import nlp


def parse_args():
    parser = argparse.ArgumentParser(
        prog="embed",
        description="Train een CBOW embeddingmodel op een *.tok bestand."
    )

    parser.add_argument(
        "tok_file",
        help="Het *.tok invoerbestand met tokens."
    )

    parser.add_argument(
        "-n",
        type=int,
        default=2,
        help="Aantal contexttokens links en rechts (standaard: 2)."
    )

    parser.add_argument(
        "-N",
        "--neurons",
        type=int,
        default=50,
        help="Aantal neuronen in de hidden layer (standaard: 50)."
    )

    parser.add_argument(
        "-o",
        "--output",
        default="embeddings.emb",
        help="Naam van het uitvoerbestand."
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=10000,
        help="Maximaal aantal trainingsvoorbeelden (standaard: 10000)."
    )

    return parser.parse_args()


def train_embedding_model(tokens, n, neurons, max_samples=10000):
    """Trains a CBOW model and returns the trained model and vocabulary."""

    if n < 1 or neurons < 1 or max_samples < 1:
        raise ValueError("n, neurons en max_samples moeten groter zijn dan 0.")

    if len(tokens) <= 2 * n:
        raise ValueError("Er zijn niet genoeg tokens voor deze windowgrootte.")

    # Vocabulary bepalen
    vocabulary = sorted(set(tokens))
    token_index = {token: i for i, token in enumerate(vocabulary)}

    # Geldige posities voor de doelwoorden bepalen
    centers = np.arange(n, len(tokens) - n)

    # Trainingsvoorbeelden verspreid over het corpus kiezen
    rng = np.random.default_rng(42)

    if len(centers) > max_samples:
        centers = np.sort(
            rng.choice(centers, size=max_samples, replace=False)
        )

    # Posities van de contextwoorden bepalen
    offsets = list(range(-n, 0)) + list(range(1, n + 1))

    rows = np.repeat(np.arange(len(centers)), len(offsets))

    cols = np.array([
        token_index[tokens[i + offset]]
        for i in centers
        for offset in offsets
    ])

    # Sparse multi-hot matrix maken
    X = csr_matrix(
        (np.ones(len(rows)), (rows, cols)),
        shape=(len(centers), len(vocabulary))
    )

    # Dubbele contextwoorden moeten de waarde 1 houden
    X.data[:] = 1

    # Doelwoorden verzamelen
    targets = np.array([tokens[i] for i in centers])

    # Neuraal netwerk maken
    model = MLPClassifier(
        hidden_layer_sizes=(neurons,),
        max_iter=20,
        random_state=42,
        verbose=True
    )

    # Model trainen
    model.fit(X, targets)

    return model, vocabulary


def save_embeddings(model, output_file, n, neurons):
    """Slaat de embeddingvectoren op als JSON in een *.emb bestand."""

    # Gewichten van de hidden layer naar de outputlaag ophalen
    embeddings = model.coefs_[1].T

    # Iedere rij koppelen aan het juiste token
    embedding_data = {
        str(token): vector.tolist()
        for token, vector in zip(model.classes_, embeddings)
    }

    # Metadata en embeddings opslaan
    output = {
        "window_size": n,
        "neurons": neurons,
        "embeddings": embedding_data
    }

    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)

    print(f"Embeddings opgeslagen in: {path}")
    print(f"Aantal embeddings: {len(embedding_data)}")


def main():
    args = parse_args()

    # Tokens inlezen
    tokens = nlp.load_tokens(args.tok_file)
    print(f"Aantal ingelezen tokens: {len(tokens)}")

    # Model trainen
    model, vocabulary = train_embedding_model(
        tokens,
        args.n,
        args.neurons,
        args.max_samples
    )

    # Embeddings opslaan
    save_embeddings(
        model,
        args.output,
        args.n,
        args.neurons
    )


if __name__ == "__main__":
    main()
