# compute_dataset_stats.py
import os
from statistics import mean
from transformers import T5TokenizerFast

from load_data import T5Dataset   


# -----------------------------------------------------------
# Utility functions
# -----------------------------------------------------------

def load_raw(data_folder, split):
    """Load raw NL and SQL before preprocessing."""
    nl_file = os.path.join(data_folder, f"{split}.nl")
    sql_file = os.path.join(data_folder, f"{split}.sql")

    if not os.path.exists(nl_file):
        raise FileNotFoundError(f"Missing {nl_file}")

    with open(nl_file, "r", encoding="utf-8") as f:
        nl = [line.strip() for line in f if line.strip()]

    sql = None
    if os.path.exists(sql_file):
        with open(sql_file, "r", encoding="utf-8") as f:
            sql = [line.strip() for line in f if line.strip()]

    return nl, sql


def compute_stats(nl_list, sql_list, tokenizer):
    """Compute dataset statistics: lengths & vocabulary sizes."""
    nl_token_lens = [len(tokenizer.encode(text)) for text in nl_list]

    if sql_list is not None:
        sql_token_lens = [len(tokenizer.encode(text)) for text in sql_list]
    else:
        sql_token_lens = None

    # Build vocabulary sets
    nl_vocab = set()
    for text in nl_list:
        nl_vocab.update(tokenizer.encode(text))

    sql_vocab = set()
    if sql_list is not None:
        for text in sql_list:
            sql_vocab.update(tokenizer.encode(text))

    return {
        "num_examples": len(nl_list),
        "mean_nl_len": mean(nl_token_lens),
        "mean_sql_len": mean(sql_token_lens) if sql_token_lens else None,
        "vocab_nl": len(nl_vocab),
        "vocab_sql": len(sql_vocab) if sql_list else None,
    }


def print_stats(title, stats):
    print(f"\n===== {title} =====")
    for k, v in stats.items():
        print(f"{k}: {v}")
    print("=" * 40)


# -----------------------------------------------------------
# Main execution
# -----------------------------------------------------------

def main():
    data_folder = "data"
    tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")

    # -------------------------------------------------------
    # 1. RAW DATA (BEFORE T5Dataset preprocessing)
    # -------------------------------------------------------
    train_nl_raw, train_sql_raw = load_raw(data_folder, "train")
    dev_nl_raw, dev_sql_raw = load_raw(data_folder, "dev")

    raw_train_stats = compute_stats(train_nl_raw, train_sql_raw, tokenizer)
    raw_dev_stats = compute_stats(dev_nl_raw, dev_sql_raw, tokenizer)

    print_stats("RAW TRAIN (Before Preprocessing)", raw_train_stats)
    print_stats("RAW DEV (Before Preprocessing)", raw_dev_stats)

    # -------------------------------------------------------
    # 2. PREPROCESSED DATA (AFTER T5Dataset normalization)
    # -------------------------------------------------------
    train_dset = T5Dataset(data_folder, "train")
    dev_dset = T5Dataset(data_folder, "dev")

    train_nl_proc = train_dset.inputs
    train_sql_proc = train_dset.targets

    dev_nl_proc = dev_dset.inputs
    dev_sql_proc = dev_dset.targets

    proc_train_stats = compute_stats(train_nl_proc, train_sql_proc, tokenizer)
    proc_dev_stats = compute_stats(dev_nl_proc, dev_sql_proc, tokenizer)

    print_stats("PROCESSED TRAIN (After Preprocessing)", proc_train_stats)
    print_stats("PROCESSED DEV (After Preprocessing)", proc_dev_stats)


if __name__ == "__main__":
    main()