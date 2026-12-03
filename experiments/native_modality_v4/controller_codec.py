"""Numerical policy inputs. Only the matched text control uses StorageAssembly."""
import hashlib
import re
from functools import lru_cache

import numpy as np


PAD, STOP, EMPTY = 0, 1, 2
LOW, HIGH = -16, 255
WIDTH = 3
VOCAB = HIGH - LOW + 4
REQUEST_WIDTH = 1024
OBS_WIDTH = 64
OBJECT_WIDTH = 32
SLOTS = 4
MAX_PACKETS = 96
MAX_TEXT = MAX_PACKETS * 5


def word(number):
    if not LOW <= number <= HIGH or type(number) is not int:
        raise ValueError(f"unrepresentable controller integer {number!r}")
    return number - LOW + 3


def encode_packet(packet):
    if not 1 <= len(packet) <= WIDTH:
        raise ValueError(f"bad packet width {len(packet)}")
    return tuple(word(n) for n in packet) + (EMPTY,) * (WIDTH - len(packet))


def decode_packet(fields):
    if fields[0] == STOP:
        return None
    result = []
    for token in fields:
        if token == EMPTY:
            break
        if not 3 <= token < VOCAB:
            raise ValueError("invalid native field ID")
        result.append(int(token) + LOW - 3)
    if not result:
        raise ValueError("empty native packet")
    return tuple(result)


@lru_cache(maxsize=16384)
def hash_index(token):
    return int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "little")


@lru_cache(maxsize=2048)
def request_features(prompt):
    terms = re.findall(r"\w+|[^\s\w]", prompt.casefold())
    counts = np.zeros(REQUEST_WIDTH, dtype=np.float32)
    def add(key, weight):
        counts[hash_index(key) % REQUEST_WIDTH] += weight
    for i, term in enumerate(terms):
        add("w/" + term, 2.0)
        if i:
            add("b/" + terms[i - 1] + "/" + term, 1.0)
        padded = "^" + term + "$"
        for j in range(len(padded) - 2):
            add("c/" + padded[j:j+3], 0.35)
    counts /= max(1., np.linalg.norm(counts))
    return counts


def numeric_features(numbers, width):
    """Signed-independent positional hashing over bounded numerical responses."""
    result = np.zeros(width, dtype=np.float32)
    for i, n in enumerate(numbers[:256]):
        index = ((i + 1) * 2654435761 ^ (n + 16) * 2246822519) % width
        result[index] += 1.
    return result / max(1., np.linalg.norm(result))


class Observation:
    def __init__(self):
        self.feedback = np.zeros(OBS_WIDTH, dtype=np.float32)
        self.objects = np.zeros((SLOTS, OBJECT_WIDTH), dtype=np.float32)

    def update(self, packet, receipt, feedback):
        if feedback:
            self.feedback = numeric_features(receipt, OBS_WIDTH)
            self.feedback[:8] = 0.
            if receipt and 0 <= receipt[0] < 8:
                self.feedback[receipt[0]] = 1.
        if packet == (2,) and receipt[0] == 0:
            # Generic discovery exposes typed signature and executable body. The
            # pointer assigns scores to these rows; their handles index outputs.
            self.objects.fill(0.)
            offset = 2
            for _ in range(receipt[1]):
                handle, revision, input_type, output_type, nins, nwords = receipt[offset:offset+6]
                offset += 6
                body = receipt[offset:offset+nwords]
                if 1 <= handle <= SLOTS:
                    self.objects[handle-1] = numeric_features(
                        (revision, input_type, output_type, nins, *body), OBJECT_WIDTH
                    )
                offset += nwords
            if offset != len(receipt):
                raise ValueError("malformed numeric object discovery")


COMMANDS = ("", "LIST", "DISCOVER", "BEGIN", "APPEND", "PROBE", "SAVE", "INSTALL",
            "RUN", "STRINGS", "CANCEL", "STAT", "READ")
OPERATIONS = ("", "ARG", "META", "ROOT", "CHILD_DIR", "MOVE", "RENAME", "CALL",
              "STRING", "CONCAT", "EQ", "SKIP_FALSE", "DUP", "DROP", "CONTENT",
              "INTEGER", "LT", "ANY", "PEER", "AND", "NOT", "EACH_FILE")


class StorageAssembly:
    """Lexical assembly baseline. Its parser is unnecessary for the native ABI."""
    def __init__(self):
        self.words = ["<pad>", "<stop>", "\n", *COMMANDS[1:], *OPERATIONS[1:]]
        self.words += [str(i) for i in range(LOW, HIGH+1)]
        if len(set(self.words)) != len(self.words):
            raise ValueError("duplicate assembly token")
        self.index = {token: i for i, token in enumerate(self.words)}

    def line(self, packet):
        action, *operands = packet
        tokens = [COMMANDS[action]]
        if action == 4:
            op = operands.pop(0)
            tokens.append(OPERATIONS[op] if 0 < op < len(OPERATIONS) else str(op))
        return [self.index[t] for t in tokens + [str(n) for n in operands] + ["\n"]]

    def parse(self, ids):
        line = " ".join(self.words[i] for i in ids).strip()
        pieces = line.split()
        if not pieces:
            raise ValueError("empty assembly command")
        action = COMMANDS.index(pieces.pop(0))
        if action == 4 and pieces and pieces[0] in OPERATIONS:
            pieces[0] = str(OPERATIONS.index(pieces[0]))
        if len(pieces) > 2:
            raise ValueError("too many operands")
        return (action, *(int(x) for x in pieces))
