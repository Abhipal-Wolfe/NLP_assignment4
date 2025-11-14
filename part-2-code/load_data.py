import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        # TODO
        self.data_folder = data_folder
        self.split = split

        # init tokenizer (fast)
        self.tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")

        ## allow a small maximum length defaults (override if you like)
        self.max_input_len = 512
        self.max_output_len = 512

        # process and populate lists
        self.inputs, self.targets = self.process_data(data_folder, split, self.tokenizer)


    def process_data(self, data_folder, split, tokenizer=None):
        """
        Loads natural language (NL) and SQL data for a given split.

        Args:
            data_folder (str): Path to data directory.
            split (str): One of {"train", "dev", "test"}.
            tokenizer: Optional tokenizer for preprocessing.

        Returns:
            inputs (list[str]): NL utterances (normalized).
            targets (list[str] or None): Corresponding SQL queries (None for test set).
        """

        # --- Step 1: Detect NL and SQL files ---
        nl_candidates = [f"{split}.nl", f"{split}.input", f"{split}.inputs", f"{split}.text"]
        sql_candidates = [f"{split}.sql", f"{split}.queries", f"{split}.outputs"]

        nl_path = next((os.path.join(data_folder, f) for f in nl_candidates if os.path.exists(os.path.join(data_folder, f))), None)
        sql_path = next((os.path.join(data_folder, f) for f in sql_candidates if os.path.exists(os.path.join(data_folder, f))), None)

        if nl_path is None:
            raise FileNotFoundError(f"No NL file found for split '{split}' in {data_folder}")

        print(f"Found input file: {os.path.basename(nl_path)}")
        if sql_path:
            print(f"Found target file: {os.path.basename(sql_path)}")
        else:
            print(f"No SQL file found for split '{split}' — targets will be None")

        # --- Step 2: Load inputs ---
        with open(nl_path, "r", encoding="utf-8") as f:
            inputs = [line.strip() for line in f if line.strip()]

        # --- Step 3: Load targets (if available) ---
        targets = None
        if sql_path:
            with open(sql_path, "r", encoding="utf-8") as f:
                targets = [line.strip() for line in f if line.strip()]
            if len(inputs) != len(targets):
                print(f"Warning: {split} has {len(inputs)} NL and {len(targets)} SQL lines — may not be aligned!")

        # --- Step 4: Load and apply alignment mappings ---
        align_path = os.path.join(data_folder, "alignment.txt")
        alignment_dict = {}
        if os.path.exists(align_path):
            with open(align_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) == 2:
                        src, tgt = parts
                        alignment_dict[src.lower()] = tgt  # keep target original case
            print(f"Loaded {len(alignment_dict)} alignment mappings.")

            def normalize_text(text):
                applied_sources = []
                text_lower = text.lower()
                for src, tgt in alignment_dict.items():
                    if src in text_lower:
                        applied_sources.append(src)
                        text_lower = text_lower.replace(src, tgt.lower())  # replace with lowercased target
                return text_lower

            inputs = [normalize_text(x) for x in inputs]

        # # --- Step 5: Optional tokenization ---
        # if tokenizer is not None:
        #     inputs = [tokenizer.encode(x, truncation=True, max_length=512) for x in inputs]
        #     if targets:
        #         targets = [tokenizer.encode(x, truncation=True, max_length=512) for x in targets]
    
        return inputs, targets
    
    def __len__(self):
        # TODO
        return len(self.inputs)


    def __getitem__(self, idx):
        # TODO
        '''
        Returns:
            input_ids: token ids for encoder (torch.LongTensor)
            target_ids: token ids for decoder target (torch.LongTensor) OR None for test
            initial_decoder_input: single int (PAD_IDX) used as first decoder input during generation/eval
        We'll not truncate here; collate fn will handle padding and truncation if needed.
        '''
        src = self.inputs[idx]
        # src = "translate English to SQL: " + src
        src = "Translate the following English description to a SQL query:" + src 
        tgt = None if self.targets is None else self.targets[idx]
        
        if not isinstance(self.inputs[idx], str):
            print(f"Bad input at index {idx}: {self.inputs[idx]}")
        
        # tokenize (without padding)
        enc = self.tokenizer.encode_plus(
            src,
            truncation=True,
            max_length=self.max_input_len,
            return_attention_mask=True,
            add_special_tokens=True,
        )
        input_ids = torch.tensor(enc['input_ids'], dtype=torch.long)

        if tgt is not None:
            # For targets we keep as token ids.
            # We will produce decoder_inputs by shifting right in collate function.
            tgt_enc = self.tokenizer.encode(
                tgt,
                truncation=True,
                max_length=self.max_output_len,
                add_special_tokens=True
            )
            target_ids = torch.tensor(tgt_enc, dtype=torch.long)
        else:
            target_ids = None

        # initial decoder input token: use PAD_IDX (T5 uses pad token as decoder_start by default)
        initial_decoder_input = torch.tensor([PAD_IDX], dtype=torch.long)

        return input_ids, enc['attention_mask'], target_ids, initial_decoder_input


def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    # TODO
    input_ids_list = [item[0] for item in batch]
    attention_mask_list = [torch.tensor(item[1], dtype=torch.long) if isinstance(item[1], (list, tuple)) else item[1] for item in batch]
    target_ids_list = [item[2] for item in batch]
    initial_decoder_inputs = torch.cat([item[3] for item in batch], dim=0)  # shape (B,)

    # pad encoder
    encoder_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=PAD_IDX)
    # attention masks: if provided as lists, convert and pad
    if isinstance(attention_mask_list[0], torch.Tensor):
        encoder_mask = pad_sequence(attention_mask_list, batch_first=True, padding_value=0)
    else:
        # fallback: create mask from encoder_ids
        encoder_mask = (encoder_ids != PAD_IDX).long()

    # For targets we need decoder_inputs (shifted right) and decoder_targets.
    # decoder_inputs: start with PAD_IDX then all tokens of target except final
    decoder_inputs = []
    decoder_targets = []

    for tgt in target_ids_list:
        # tgt is a tensor of token ids
        # decoder_target is the full target sequence (we will compute loss against this)
        decoder_targets.append(tgt)

        # create decoder_input by shifting right: [PAD_IDX] + tgt[:-1]
        if tgt is None:
            # shouldn't happen in normal_collate_fn since train/dev have targets
            di = torch.tensor([PAD_IDX], dtype=torch.long)
        else:
            if tgt.size(0) == 0:
                di = torch.tensor([PAD_IDX], dtype=torch.long)
            else:
                shifted = torch.cat([torch.tensor([PAD_IDX], dtype=torch.long), tgt[:-1]], dim=0)
                di = shifted
        decoder_inputs.append(di)

    # pad decoder inputs and targets
    decoder_inputs_padded = pad_sequence(decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    decoder_targets_padded = pad_sequence(decoder_targets, batch_first=True, padding_value=PAD_IDX)

    return encoder_ids, encoder_mask, decoder_inputs_padded, decoder_targets_padded, initial_decoder_inputs


def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    # TODO
    input_ids_list = [item[0] for item in batch]
    attention_mask_list = [torch.tensor(item[1], dtype=torch.long) if isinstance(item[1], (list, tuple)) else item[1] for item in batch]
    initial_decoder_inputs = torch.cat([item[3] for item in batch], dim=0)  # shape (B,)

    encoder_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=PAD_IDX)
    if isinstance(attention_mask_list[0], torch.Tensor):
        encoder_mask = pad_sequence(attention_mask_list, batch_first=True, padding_value=0)
    else:
        encoder_mask = (encoder_ids != PAD_IDX).long()

    return encoder_ids, encoder_mask, initial_decoder_inputs


def get_dataloader(batch_size, split, num_workers=0):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn,  num_workers=num_workers,  pin_memory=True, persistent_workers=True if num_workers > 0 else False)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train", num_workers=18)
    dev_loader = get_dataloader(batch_size, "dev", num_workers=18)
    test_loader = get_dataloader(test_batch_size, "test", num_workers=18)
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines


def load_prompting_data(data_folder):
    """
    Load raw text prompts and targets for external prompting experiments.

    Returns:
        train_x, train_y, dev_x, dev_y, test_x
    This function tries common filenames; adapt if your dataset uses different names.
    """
    def try_load(name):
        p = os.path.join(data_folder, name)
        if os.path.exists(p):
            return load_lines(p)
        return None

    # Input (natural language) files
    train_x = try_load('train.nl') or try_load('train.input') or try_load('train.inputs') or try_load('train.src') or try_load('train.txt')
    dev_x = try_load('dev.nl') or try_load('dev.input') or try_load('dev.src') or try_load('dev.txt')
    test_x = try_load('test.nl') or try_load('test.input') or try_load('test.src') or try_load('test.txt')

    # Target (SQL) files
    train_y = try_load('train.sql') or try_load('train.outputs') or try_load('train.tgt')
    dev_y = try_load('dev.sql') or try_load('dev.outputs')

    # Basic sanity checks
    if train_x is None or train_y is None:
        raise FileNotFoundError("Could not find train files in data folder for prompting.")
    if dev_x is None or dev_y is None:
        raise FileNotFoundError("Could not find dev files in data folder for prompting.")
    if test_x is None:
        # test may be absent, return empty list
        test_x = []

    return train_x, train_y, dev_x, dev_y, test_x