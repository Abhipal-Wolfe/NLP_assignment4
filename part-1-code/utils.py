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
from nltk.tokenize import word_tokenize, sent_tokenize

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


# Define nearby keys for vowels on QWERTY
qwerty_near_vowels = {
    "a": ["s", "q", "z"], "e": ["w", "r", "d"], "i": ["o", "u", "k"], 
    "o": ["i", "p", "l"], "u": ["y", "i", "j"]
}

synonym_cache = {}

def get_synonyms(word):
    if word.lower() in synonym_cache:
        return synonym_cache[word.lower()]
    
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            if lemma.name().lower() != word.lower():
                synonyms.add(lemma.name().replace("_", " "))
    synonyms = list(synonyms)
    synonym_cache[word.lower()] = synonyms
    return synonyms

def introduce_typo(word, typo_prob=0.2):
    new_word = list(word)
    for i, char in enumerate(word):
        if char.lower() in qwerty_near_vowels and random.random() < typo_prob:
            new_word[i] = random.choice(qwerty_near_vowels[char.lower()])
    return "".join(new_word)

# Batched version
def custom_transform(examples, synonym_prob=0.3, typo_prob=0.2, shuffle_sentences=False):
    # examples["text"] is a list of strings
    transformed_texts = []
    for text in examples["text"]:
        sentences = text.split(". ")  # simple sentence split
        if shuffle_sentences and len(sentences) > 1:
            random.shuffle(sentences)
        new_sentences = []
        for sent in sentences:
            words = sent.split()
            new_words = []
            for word in words:
                if word.isalpha():
                    if random.random() < synonym_prob:
                        synonyms = get_synonyms(word)
                        if synonyms:
                            new_words.append(random.choice(synonyms))
                            continue
                    if random.random() < typo_prob:
                        new_words.append(introduce_typo(word))
                        continue
                new_words.append(word)
            new_sentences.append(" ".join(new_words))
        transformed_texts.append(" ".join(new_sentences))
    return {"text": transformed_texts}  # must return a list for batched=True