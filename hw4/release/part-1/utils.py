import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


QWERTY_NEIGHBORS = {
    "a": "qwsz", "b": "vghn", "c": "xdfv", "d": "erfcxs", "e": "rdsw",
    "f": "rtgvcd", "g": "tyhbvf", "h": "yujnbg", "i": "uojk", "j": "uikmnh",
    "k": "iolmj", "l": "opk", "m": "njk", "n": "bhjm", "o": "pikl",
    "p": "ol", "q": "wa", "r": "tfde", "s": "wedxza", "t": "ygfr",
    "u": "yihj", "v": "cfgb", "w": "qase", "x": "zsdc", "y": "uhgt",
    "z": "asx"
}

def typo_word(word, char_prob=0.5, max_changes=2):
    chars = list(word)
    changes = 0

    indices = list(range(len(chars)))
    random.shuffle(indices)

    for i in indices:
        ch = chars[i]
        low = ch.lower()
        if low in QWERTY_NEIGHBORS and random.random() < char_prob:
            repl = random.choice(QWERTY_NEIGHBORS[low])
            chars[i] = repl.upper() if ch.isupper() else repl
            changes += 1
            if changes >= max_changes:
                break

    return "".join(chars)

def custom_transform(example):
    tokens = word_tokenize(example["text"])
    new_tokens = []

    for tok in tokens:
        if tok.isalpha() and len(tok) >= 4 and random.random() < 0.5:
            new_tokens.append(typo_word(tok, char_prob=0.5, max_changes=3))
        else:
            new_tokens.append(tok)

    example["text"] = TreebankWordDetokenizer().detokenize(new_tokens)
    return example