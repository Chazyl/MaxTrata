#!/usr/bin/env python3
"""Pure-stdlib text layer for the acquired HF tokenizer (encode/decode/chat prompt).

The container in this phase has no third-party ``regex`` and no ``tokenizers``
package.  This module therefore reproduces the two things the runtime gate needs
from the model's ``tokenizer.json`` + ``chat_template.jinja`` using only the Python
standard library:

* the byte-level BPE vocabulary and merge ranks (GPT-2 byte<->unicode alphabet);
* a leftmost-first scan that splits text with the same o200k pattern the model
  declares, so a word is BPE-merged as one piece rather than crossing a boundary;
* the literal special/role tokens taken from ``added_tokens`` and the template, so
  the fixed chat prompt is built from real role tokens rather than guessed ids.

It never guesses a token id and never invents a merge: every id it emits comes from
the file.  ``decode(encode(text)) == text`` is asserted for the fixed prompt and a
UTF-8 corpus, because the byte layer is lossless - that check catches a wrong
alphabet offset or a merge applied in the wrong order, both of which still produce
plausible-looking ids.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import unicodedata

# ---------------------------------------------------------------------------
# GPT-2 byte-level alphabet (reversible)
# ---------------------------------------------------------------------------

def bytes_to_unicode():
    """256 bytes -> 256 printable code points; the order of the shift is the point."""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {c: b for b, c in BYTE_TO_UNICODE.items()}

# Contraction suffixes allowed by the o200k pattern, case-insensitively.
_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
_SPECIAL_LITERAL_RE = re.compile(r"<\|[A-Za-z0-9_]+\|>")


def _cat(ch):
    return unicodedata.category(ch)


def _is_letter(ch):
    return _cat(ch)[0] == "L"


def _is_number(ch):
    return _cat(ch)[0] == "N"


def _is_whitespace(ch):
    return ch.isspace()


def _in_first(ch):
    # [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    c = _cat(ch)
    return c in ("Lu", "Lt", "Lm", "Lo") or c[0] == "M"


def _in_second(ch):
    # [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    c = _cat(ch)
    return c == "Ll" or c in ("Lm", "Lo") or c[0] == "M"


def _match_letters(text, start):
    """End index of a letter run at ``start`` (alt1: first* second+; alt2: first+ second*), else None."""
    n = len(text)
    j = start
    while j < n and _in_first(text[j]):
        j += 1
    first_len = j - start
    second_start = j
    while j < n and _in_second(text[j]):
        j += 1
    second_len = j - second_start
    if first_len == 0 and second_len == 0:
        return None
    k = j
    for suffix in _CONTRACTIONS:
        if text[k:k + len(suffix)].lower() == suffix:
            k += len(suffix)
            break
    return k


def _match_word(text, i):
    n = len(text)
    if i < n and text[i] not in "\r\n" and not _is_letter(text[i]) and not _is_number(text[i]):
        end = _match_letters(text, i + 1)
        if end is not None:
            return end
    return _match_letters(text, i)


def _match_punct(text, i):
    n = len(text)
    j = i
    if j < n and text[j] == " ":
        j += 1
    start = j
    while j < n and not _is_whitespace(text[j]) and not _is_letter(text[j]) and not _is_number(text[j]):
        j += 1
    if j == start:
        return None
    while j < n and text[j] in "\r\n/":
        j += 1
    return j


def split_pretokens(text):
    """Split ``text`` by the o200k rule the model declares (leftmost, alternative order)."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        end = _match_word(text, i)
        if end is None and _is_number(text[i]):
            end = i
            while end < n and _is_number(text[end]) and end - i < 3:
                end += 1
        if end is None:
            end = _match_punct(text, i)
        if end is None and _is_whitespace(text[i]):
            end = i
            while end < n and _is_whitespace(text[end]):
                end += 1
        if end is None:
            end = i + 1  # every position must advance; keeps the split a full partition
        out.append(text[i:end])
        i = end
    return out


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class Tokenizer:
    def __init__(self, token_to_id, id_to_token, merges, special_ids, ignore_merges, meta=None):
        self.token_to_id = token_to_id
        self.id_to_token = id_to_token
        self.special_ids = dict(special_ids)
        self.ignore_merges = bool(ignore_merges)
        self.ranks = {}
        for rank, pair in enumerate(merges):
            self.ranks[(pair[0], pair[1])] = rank
        self.meta = meta or {}

    # -- construction -----------------------------------------------------
    @classmethod
    def from_files(cls, tokenizer_json, chat_template):
        with open(tokenizer_json, encoding="utf-8") as stream:
            document = json.load(stream)
        model = document.get("model") or {}
        if model.get("type") != "BPE":
            raise ValueError("tokenizer.json model.type is not BPE: %r" % (model.get("type"),))
        token_to_id = {str(tok): int(idx) for tok, idx in (model.get("vocab") or {}).items()}
        merges = []
        for merge in model.get("merges") or []:
            if isinstance(merge, str):
                left, sep, right = merge.partition(" ")
                if not sep:
                    raise ValueError("merge is not a pair: %r" % (merge,))
                merges.append((left, right))
            else:
                merges.append((str(merge[0]), str(merge[1])))

        added = document.get("added_tokens") or []
        special_ids = {}
        for row in added:
            content = str(row.get("content"))
            idx = int(row.get("id"))
            token_to_id[content] = idx
            if row.get("special"):
                special_ids[content] = idx

        n = max(token_to_id.values()) + 1
        id_to_token = [None] * n
        for tok, idx in token_to_id.items():
            if 0 <= idx < n and id_to_token[idx] is None:
                id_to_token[idx] = tok
        # A hole would make decode() fabricate bytes; refuse rather than guess.
        for idx, tok in enumerate(id_to_token):
            if tok is None:
                raise ValueError("tokenizer.json leaves id %d without a token" % idx)

        pattern = json.dumps(document.get("pre_tokenizer") or {})
        ignore_merges = "\\p{Lu}" in pattern or "\\p{Ll}" in pattern  # o200k shape

        template_text = ""
        if chat_template and os.path.isfile(chat_template):
            with open(chat_template, encoding="utf-8") as stream:
                template_text = stream.read()
        literals = _SPECIAL_LITERAL_RE.findall(template_text)
        role_tokens = {}
        for literal in literals:
            if literal in special_ids:
                role_tokens[literal] = special_ids[literal]
        construction = "chat_template literals verified against added_tokens" if role_tokens else \
            "chat_template unreadable; used added_tokens literals"
        if not role_tokens:
            role_tokens = dict(special_ids)

        meta = {
            "vocab_size": len(token_to_id),
            "merge_count": len(merges),
            "special_count": len(special_ids),
            "ignore_merges": ignore_merges,
            "role_tokens": role_tokens,
            "special_construction": construction,
        }
        return cls(token_to_id, id_to_token, merges, special_ids, ignore_merges, meta)

    # -- BPE --------------------------------------------------------------
    def _bpe(self, word):
        ranks = self.ranks
        parts = list(word)
        while len(parts) > 1:
            best = None
            best_rank = None
            for i in range(len(parts) - 1):
                rank = ranks.get((parts[i], parts[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best, best_rank = i, rank
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    def _encode_plain(self, segment):
        out = []
        for piece in split_pretokens(segment):
            mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
            if self.ignore_merges and mapped in self.token_to_id:
                out.append(self.token_to_id[mapped])
                continue
            for tok in self._bpe(mapped):
                idx = self.token_to_id.get(tok)
                if idx is None:
                    raise KeyError("BPE produced a token outside the vocabulary: %r" % (tok,))
                out.append(idx)
        return out

    # -- encode / decode --------------------------------------------------
    def encode(self, text):
        specials = sorted(self.special_ids.items(), key=lambda kv: len(kv[0]), reverse=True)
        out = []
        plain = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for literal, idx in specials:
                if text.startswith(literal, i):
                    matched = (literal, idx)
                    break
            if matched is not None:
                if plain:
                    out.extend(self._encode_plain("".join(plain)))
                    plain = []
                out.append(matched[1])
                i += len(matched[0])
            else:
                plain.append(text[i])
                i += 1
        if plain:
            out.extend(self._encode_plain("".join(plain)))
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for idx in ids:
            if idx < 0 or idx >= len(self.id_to_token):
                raise IndexError("token id %d is outside the vocabulary (%d)" % (idx, len(self.id_to_token)))
            token = self.id_to_token[idx]
            if token in self.special_ids:
                raw.extend(token.encode("utf-8"))
            else:
                for ch in token:
                    byte = UNICODE_TO_BYTE.get(ch)
                    if byte is None:
                        raise KeyError("token %d contains a character outside the byte alphabet: %r" % (idx, ch))
                    raw.append(byte)
        return bytes(raw).decode("utf-8", errors=errors)

    # -- chat prompt ------------------------------------------------------
    def encode_chat(self, user_text, effort="0.0"):
        prompt = build_chat_prompt(user_text, self.meta["role_tokens"], effort)
        ids = self.encode(prompt)
        return {"prompt": prompt, "ids": ids, "role_tokens": dict(self.meta["role_tokens"])}


def build_chat_prompt(user_text, role_tokens, effort="0.0"):
    """Render one user turn exactly as chat_template.jinja does, then cue the model turn.

    ``effort`` is the template's ``reasoning_effort``; 0.0 asks for a direct answer so a
    16-token greedy window can contain the factual marker.
    """
    def tok(name):
        literal = "<|%s|>" % name
        if literal not in role_tokens:
            raise KeyError("chat template role token %s is not in added_tokens" % literal)
        return literal

    parts = [
        tok("message_system"), tok("content_text"),
        "Thinking effort level: " + str(effort), tok("end_message"),
        tok("message_user"), tok("content_text"), user_text, tok("end_message"),
        # Generation cue: the open assistant turn the template emits for an assistant message.
        tok("message_model"), tok("content_text"),
    ]
    return "".join(parts)


def cross_check(tokenizer_json, prompt, expected_ids):
    """Compare ids against terminal/tools/strata_tokenizer.py when its regex dependency exists."""
    here = os.path.dirname(os.path.abspath(__file__))
    terminal_tools = os.path.join(os.path.dirname(here), "terminal", "tools")
    if terminal_tools not in sys.path:
        sys.path.insert(0, terminal_tools)
    try:
        import strata_tokenizer  # noqa: E402
    except Exception as exc:  # noqa: BLE001 - the dependency being absent is the expected case
        return {"available": False, "reason": "%s: %s" % (type(exc).__name__, exc)}
    reference = strata_tokenizer.Tokenizer.from_hf(tokenizer_json, pre="gpt-4o")
    got = reference.encode(prompt, parse_special=True)
    return {"available": True, "match": got == list(expected_ids), "reference_ids": got}


def load_tokenizer(tokenizer_json, chat_template=None):
    return Tokenizer.from_files(tokenizer_json, chat_template)


# ---------------------------------------------------------------------------
# Self-test (hermetic; optional real files)
# ---------------------------------------------------------------------------

def _write_synthetic(directory):
    vocab = {BYTE_TO_UNICODE[b]: b for b in range(256)}
    vocab["ab"] = 256
    vocab["abc"] = 257  # filler so the additive special ids below leave no hole
    document = {
        "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"]]},
        "added_tokens": [
            {"id": 258, "content": "<|message_user|>", "special": True},
            {"id": 259, "content": "<|end_message|>", "special": True},
            {"id": 260, "content": "<|content_text|>", "special": True},
            {"id": 261, "content": "<|message_model|>", "special": True},
            {"id": 262, "content": "<|message_system|>", "special": True},
        ],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "x"}, "behavior": "Isolated"},
            {"type": "ByteLevel", "add_prefix_space": False},
        ]},
        "decoder": {"type": "ByteLevel"},
    }
    tokenizer_json = os.path.join(directory, "tokenizer.json")
    with open(tokenizer_json, "w", encoding="utf-8") as stream:
        json.dump(document, stream)
    template = os.path.join(directory, "chat_template.jinja")
    with open(template, "w", encoding="utf-8") as stream:
        stream.write("{{ '<|message_system|>' }}<|content_text|><|end_message|>"
                     "{{ '<|message_user|>' }}<|content_text|><|end_message|>"
                     "{{ '<|message_model|>' }}<|content_text|>")
    return tokenizer_json, template


def self_test(tokenizer_json=None, chat_template=None):
    problems = []
    corpus = ["The capital of France is", "Hello, world!", "  runs \t of \n whitespace  ",
              "naïve café", "你好，世界", "مرحبا", "👋🚀🇺🇸", "e\u0301 combining", "x" * 200]

    expected_split = ["The", " capital", " of", " France", " is"]
    if split_pretokens("The capital of France is") != expected_split:
        problems.append("o200k split mismatch: %r" % (split_pretokens("The capital of France is"),))

    with tempfile.TemporaryDirectory() as directory:
        synthetic_json, synthetic_template = _write_synthetic(directory)
        tok = load_tokenizer(synthetic_json, synthetic_template)
        if tok.encode("ab") != [256]:
            problems.append("synthetic merge did not produce token 256")
        ids = tok.encode("<|message_user|>hi<|end_message|>")
        if not ids or ids[0] != 258 or ids[-1] != 259:
            problems.append("synthetic special-token scan failed: %r" % (ids,))
        for text in corpus:
            if tok.decode(tok.encode(text)) != text:
                problems.append("synthetic round trip failed: %r" % (text,))
        chat = tok.encode_chat("The capital of France is")
        if tok.decode(chat["ids"]) != chat["prompt"]:
            problems.append("synthetic chat prompt round trip failed")

    if tokenizer_json:
        real = load_tokenizer(tokenizer_json, chat_template)
        chat = real.encode_chat("The capital of France is")
        if real.decode(chat["ids"]) != chat["prompt"]:
            problems.append("real chat prompt does not round trip")
        for text in corpus:
            if real.decode(real.encode(text)) != text:
                problems.append("real round trip failed: %r" % (text,))
        print(json.dumps({"real_prompt": chat["prompt"], "real_prompt_ids": chat["ids"],
                          "meta": real.meta}, ensure_ascii=False))

    if problems:
        for problem in problems:
            print("FAIL " + problem)
        return 1
    print("SELF-TEST OK")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--template", default=None)
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test(args.tokenizer, args.template)
    parser.error("nothing to do; pass --self-test")
    return 2


if __name__ == "__main__":
    sys.exit(main())
