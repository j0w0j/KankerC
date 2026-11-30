from pathlib import Path
import re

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

def basic_tokenize(text : str):
    """Zet tekst om naar kleine letters en haalt losse woorden/leestekens op"""
    text = text.lower()
    # pakt hele woorden/cijfers of losse leestekens spaties doen hier niet mee
    return re.findall(r"\w+|[^\w\s]",text, flags=re.UNICODE)

def count_tokens(tokens: list[str]):
    """telt hoevaak elk token in 1 document voorkomt"""
    counts : dict[str,int]= {}
    for token in tokens:
        counts[token] = counts.get(token,0)+1
    return counts

def build_vocab(tokenized_docs: list[list[str]]):
    """Maakt een vaste mapping van token -> kolom-index."""
    vocab: dict[str, int] = {}
    for tokens in tokenized_docs:
        for token in tokens:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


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