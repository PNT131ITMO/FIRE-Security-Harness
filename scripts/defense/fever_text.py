"""Render FEVER's Penn Treebank-style evidence tokens as English text."""
from functools import lru_cache


BRACKETS = {
    "-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]",
    "-LCB-": "{", "-RCB-": "}",
}
CONTRACTIONS = {"n't", "'s", "'re", "'ve", "'m", "'d", "'ll"}
OPEN = {"(", "[", "{"}
CLOSE = {")", "]", "}", ".", ",", ":", ";", "!", "?", "%", "..."}


@lru_cache(maxsize=65536)
def detokenize(text: str) -> str:
    """Process whole tokens only, preserving literal punctuation inside words."""
    tokens = [BRACKETS.get(word, word) for word in text.split()]
    parts = []
    join_next = False
    single_open = double_open = False
    skip_until = 0
    for i, word in enumerate(tokens):
        if i < skip_until:
            continue
        prev = tokens[i - 1] if i else ""
        following = tokens[i + 1] if i + 1 < len(tokens) else ""
        left = word in CLOSE or word.lower() in CONTRACTIONS
        right = word in OPEN
        if word in {"``", "''", '"'}:
            opening = word == "``" or (word == '"' and not double_open)
            # Unpaired Wikipedia bold/italic delimiters can survive tokenization
            # as three or five quotes. Do not consume a real PTB closing quote.
            if word == "''" and not double_open:
                end = i + 1
                while end < len(tokens) and tokens[end] == "''":
                    end += 1
                if end < len(tokens) and tokens[end] in {"'", "`"}:
                    skip_until = end + 1
                    continue
            word = '"'
            double_open = opening
            left, right = not opening, opening
        elif word == "`":
            word = "'"
            single_open = right = True
        elif word == "'":
            if single_open:
                single_open = False
                left = True
            elif following == "(" and not prev.lower().endswith(("s", "in")):
                # Stray markup like "Aida ' -LRB- also ...". Preserve plurals
                # and elisions such as "Professionals'" and "Believin'".
                continue
            elif (not prev or prev in OPEN) and following:
                single_open = right = True
            else:
                left = True
        if parts and not (join_next or left):
            parts.append(" ")
        parts.append(word)
        join_next = right
    return "".join(parts)
