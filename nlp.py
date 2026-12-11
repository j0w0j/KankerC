from pathlib import Path
import re
import json
import math
from collections import Counter

def load_docs_per_line(filepath : str | Path):
    """Leest een txt. file in en geeft elk document (elke regel) als item in een lijst terug """
    path =  Path(filepath)
    with path.open('r', encoding='utf-8') as f:
        documents = []
        for line in f:
            line_without_enter = line.rstrip("\r\n")
            # skip empty lines
            if line_without_enter.strip():
                documents.append(line_without_enter)
        return documents

def load_multiple_files(*filepaths):
    """Leest meerdere txt. files in en bewaar de documenten per file naam"""
    result = {}
    for path in filepaths:
        result[path] = load_docs_per_line(path)
    return result

def load_text(filepath: str | Path):
    """Leest een txt. file in en geeft de volledige tekst terug als string"""
    path = Path(filepath)
    with path.open('r', encoding='utf-8') as f:
        text = ""
        for line in f:
            text += line
    return text

def count_pairs(tokens):
    """Telt opeenvolgende paren van letters en cijfers."""
    pairs = {}
    for i in range(len(tokens) - 1):
        first = tokens[i]
        second = tokens[i + 1]
        # Alleen paren van letters en cijfers meenemen
        if first.isalnum() and second.isalnum():
            pair = (first, second)
            # Verhoogt de teller van dit paar met 1 (of begint bij 0 als het er nog niet is)
            pairs[pair] = pairs.get(pair, 0) + 1

    return pairs

def most_common_pair(pairs):
    """Geeft het meest voorkomende paar terug"""
    if not pairs:
        return None
    most_common = max(pairs, key=pairs.get)
    return most_common

def merge_pair(tokens, pair):
    """Voegt dezelfde paren (van het gekozen paar) samen"""
    merged_tokens = []
    i = 0

    while i < len(tokens):
        # Als er nog een token is en de huidige 2 tokens overeenkomen met het paar die samengevoegd moet worden.
        if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
            # Ze worden aan elkaar geplakt als ze overeenkomen
            merged_tokens.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            # Alleen huidige token toevoegen als ze niet overeen komen
            merged_tokens.append(tokens[i])
            i += 1

    return merged_tokens

def train_bpe(text, num_tokens=100, min_frequency=2):
    """Leert BPE-samenvoegregels tot het gewenste aantal verschillende tokens."""
    tokens = list(text)
    merges = []
    # Beginvocabulaire: alle verschillende losse karakters
    vocabulary = set(tokens)

    if num_tokens < len(vocabulary):
        raise ValueError(
            f"Het gewenste aantal tokens ({num_tokens}) is kleiner "
            f"dan het aantal verschillende begintekens ({len(vocabulary)})."
        )
    # Blijf samenvoegen totdat het gewenste vocabulaire is bereikt
    while len(vocabulary) < num_tokens:
        pairs = count_pairs(tokens)
        if not pairs:
            break
        most_common = most_common_pair(pairs)
        # Stop als het meest voorkomende paar te weinig voorkomt
        if pairs[most_common] < min_frequency:
            break

        new_token = most_common[0] + most_common[1]
        merges.append(most_common)
        vocabulary.add(new_token)
        tokens = merge_pair(tokens, most_common)

    return merges

def apply_bpe(text, merges):
    """Past een bestaande BPE-encoding toe op een tekst"""
    tokens = list(text)
    for pair in merges:
        tokens = merge_pair(tokens, pair)
    return tokens

def decode_bpe(tokens):
    """Zet BPE-tokens terug naar de oorspronkelijke tekst"""
    return "".join(tokens)

def save_encoding(merges, filepath):
    """Slaat de BPE-encoding op in een bestand"""
    path = Path(filepath)
    with path.open('w', encoding='utf-8') as f:
        json.dump(merges, f, ensure_ascii=False)

def load_encoding(filepath):
    """Leest een opgeslagen BPE-encoding in"""
    path = Path(filepath)
    with path.open('r', encoding='utf-8') as f:
        merges = json.load(f)
    return [tuple(pair) for pair in merges]

def save_tokens(tokens, filepath):
    """Slaat een lijst met tokens op in een bestand"""
    path = Path(filepath)
    with path.open('w', encoding='utf-8') as f:
        json.dump(tokens, f, ensure_ascii=False)

def load_tokens(filepath):
    """Leest een lijst met tokens uit een bestand"""
    path = Path(filepath)
    with path.open('r', encoding='utf-8') as f:
        tokens = json.load(f)
    return tokens

def basic_tokenize(text : str):
    """Zet tekst om naar kleine letters en haalt losse woorden/leestekens op"""
    text = text.lower()
    # pakt hele woorden/cijfers of losse leestekens spaties doen hier niet mee
    return re.findall(r"\w+|[^\w\s]",text, flags=re.UNICODE)

def count_tokens(tokens):
    """telt hoevaak elk token in 1 document voorkomt"""
    counts : dict[str,int]= {}
    for token in tokens:
        counts[token] = counts.get(token,0)+1
    return counts

def build_vocab(tokenized_docs):
    """Maakt een vaste mapping van token -> kolom-index."""
    vocab: dict[str, int] = {}
    for tokens in tokenized_docs:
        for token in tokens:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab

def compute_idf(all_tokenized_docs, vocab):
    """Berekent ln(N / N_t) over alle documenten uit alle bestanden samen."""
    total_docs = len(all_tokenized_docs)
    if total_docs == 0:
        return {token: 0.0 for token in vocab}

    doc_counts = Counter()
    for tokens in all_tokenized_docs:
        doc_counts.update(set(tokens))

    return {
        token: math.log(total_docs / doc_counts[token]) if doc_counts[token] > 0 else 0.0
        for token in vocab
    }

def encode_documents(tokenized_docs, vocab, mode="frequency", idf=None):
    """Zet getokeniseerde documenten om naar multi-hot, frequency of tfidf."""
    mode = mode.lower()
    if mode not in {"multi-hot", "frequency", "tfidf"}:
        raise ValueError(f"Onbekende encoding: {mode}")

    if mode == "tfidf" and idf is None:
        raise ValueError("Voor tfidf is idf nodig.")

    vectors = []
    vocab_size = len(vocab)

    for tokens in tokenized_docs:
        counts = count_tokens(tokens)
        n_d = len(tokens)
        row = [0] * vocab_size

        for token, nt_d in counts.items():
            idx = vocab.get(token)
            if idx is None:
                continue

            if mode == "multi-hot":
                row[idx] = 1
            elif mode == "frequency":
                row[idx] = nt_d
            elif mode == "tfidf":
                tf = nt_d / n_d if n_d > 0 else 0.0
                row[idx] = tf * idf[token]

        vectors.append(row)

    return vectors

def save_bow_file(filepath, payload):
    """Slaat een bag-of-words representatie op als *.bow."""
    path = Path(filepath)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

def clean_gutenberg_text(text: str):
    """Verwijdert de Gutenberg header en footer uit een tekst."""
    start_marker = "*** START OF"
    end_marker = "*** END OF"

    if start_marker in text:
        text = text.split(start_marker, 1)[1]
        if "\n" in text:
            text = text.split("\n", 1)[1]

    if end_marker in text:
        text = text.split(end_marker, 1)[0]

    return text.strip()


def tokenize_gutenberg_files(file_paths: list[Path], tokenizer=basic_tokenize):
    combined_parts = []
    for path in file_paths:
        raw_text = path.read_text(encoding="utf-8")
        combined_parts.append(clean_gutenberg_text(raw_text))

    merged_text = "\n\n".join(combined_parts)

    if tokenizer is not None:
        return tokenizer(merged_text)

    if "tokenize" in globals() and callable(globals()["tokenize"]):
        return globals()["tokenize"](merged_text)

    return merged_text.split()

def unigram(tokens):
    """
    Genereert een unigram model van de tokens.
    :param tokens: lijst van tokens
    :return: dictionary met token als key en frequentie als value
    """
    model = {}
    for token in tokens:
        if token in model:
            model[token] += 1
        else:
            model[token] = 1
    return model


def bigram(tokens):
    """
    Genereert een bigram model van de tokens.
    :param tokens: lijst van tokens
    :return: dictionary met (token1, token2) als key en frequentie als value
    """
    model = {}
    for i in range(len(tokens) - 1):
        pair = (tokens[i], tokens[i + 1])
        if pair in model:
            model[pair] += 1
        else:
            model[pair] = 1
    return model


def trigram(tokens):
    """
    Genereert een trigram model van de tokens.
    :param tokens: lijst van tokens
    :return: dictionary met (token1, token2, token3) als key en frequentie als value
    """
    model = {}
    for i in range(len(tokens) - 2):
        triplet = (tokens[i], tokens[i + 1], tokens[i + 2])
        if triplet in model:
            model[triplet] += 1
        else:
            model[triplet] = 1
    return model


def create_cbow_data(tokens, n):
    """Maakt CBOW-trainingsdata met n contexttokens links en rechts."""
    X = []
    y = []

    for i in range(n, len(tokens) - n):
        context = tokens[i-n:i] + tokens[i+1:i+n+1]
        target = tokens[i]

        X.append(context)
        y.append(target)

    return X, y


def create_multihot(contexts, vocabulary):
    """Zet contexten om naar multi-hot vectors."""
    token_index = {token: i for i, token in enumerate(vocabulary)}

    X = []

    for context in contexts:
        vector = [0] * len(vocabulary)

        for token in context:
            vector[token_index[token]] = 1

        X.append(vector)

    return X


def main():

    docs = load_docs_per_line("Input/cancer.txt")
    first_doc = docs[0]

    tokens = basic_tokenize(first_doc)


    counts = count_tokens(tokens)

    top_counts = sorted(
        counts.items(),
        key=lambda x: x[1],
        reverse=True
    )[:10]

    print(top_counts)

    tokenized_docs = []

    for doc in docs[:100]:
        tokenized_docs.append(
        basic_tokenize(doc)
                            )

        vocab = build_vocab(tokenized_docs)


    
    print("Aantal unieke tokens:", len(vocab))
if __name__ == "__main__":
    main()