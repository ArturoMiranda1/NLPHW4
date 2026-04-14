import json
import os
from statistics import mean

from transformers import T5TokenizerFast

from load_data import T5Dataset


DATA_DIR = "data"
MODEL_NAME = "google-t5/t5-small"


def load_lines(path):
    with open(path, "r") as f:
        return [line.rstrip("\n") for line in f]


def token_lengths(lines, tokenizer, add_special_tokens):
    return [
        len(tokenizer.encode(line, add_special_tokens=add_special_tokens))
        for line in lines
    ]


def vocab_size(lines, tokenizer, add_special_tokens):
    vocab = set()
    for line in lines:
        vocab.update(tokenizer.encode(line, add_special_tokens=add_special_tokens))
    return len(vocab)


def raw_split_stats(split, tokenizer):
    nl_lines = load_lines(os.path.join(DATA_DIR, f"{split}.nl"))
    sql_lines = load_lines(os.path.join(DATA_DIR, f"{split}.sql"))

    return {
        "num_examples": len(nl_lines),
        "mean_sentence_length": mean(token_lengths(nl_lines, tokenizer, add_special_tokens=False)),
        "mean_sql_query_length": mean(token_lengths(sql_lines, tokenizer, add_special_tokens=False)),
        "vocab_size_nl": vocab_size(nl_lines, tokenizer, add_special_tokens=False),
        "vocab_size_sql": vocab_size(sql_lines, tokenizer, add_special_tokens=False),
    }


def processed_split_stats(split):
    dataset = T5Dataset(DATA_DIR, split)

    encoder_lengths = [len(example["encoder_ids"]) for example in dataset.examples]
    decoder_target_lengths = [len(example["decoder_target_ids"]) for example in dataset.examples]

    nl_vocab = set()
    sql_vocab = set()
    for example in dataset.examples:
        nl_vocab.update(example["encoder_ids"].tolist())
        sql_vocab.update(example["decoder_target_ids"].tolist())

    return {
        "model_name": MODEL_NAME,
        "mean_sentence_length": mean(encoder_lengths),
        "mean_sql_query_length": mean(decoder_target_lengths),
        "vocab_size_nl": len(nl_vocab),
        "vocab_size_sql": len(sql_vocab),
    }


def main():
    tokenizer = T5TokenizerFast.from_pretrained(MODEL_NAME)

    stats = {
        "before_preprocessing": {
            "train": raw_split_stats("train", tokenizer),
            "dev": raw_split_stats("dev", tokenizer),
        },
        "after_preprocessing": {
            "train": processed_split_stats("train"),
            "dev": processed_split_stats("dev"),
        },
    }

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
