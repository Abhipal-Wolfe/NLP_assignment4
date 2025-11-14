import os, argparse, random
from tqdm import tqdm

import torch
from transformers import GemmaTokenizerFast, GemmaForCausalLM
from transformers import GemmaTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig

from utils import set_random_seeds, compute_metrics, save_queries_and_records, compute_records
from prompting_utils import read_schema, extract_sql_query, save_logs
from load_data import load_prompting_data
import pickle

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu') # you can add mps


def get_args():
    '''
    Arguments for prompting. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(
        description='Text-to-SQL experiments with prompting.')

    parser.add_argument('-s', '--shot', type=int, default=0,
                        help='Number of examples for k-shot learning (0 for zero-shot)')
    parser.add_argument('-p', '--ptype', type=int, default=0,
                        help='Prompt type')
    parser.add_argument('-m', '--model', type=str, default='gemma',
                        help='Model to use for prompting: gemma (gemma-1.1-2b-it) or codegemma (codegemma-7b-it)')
    parser.add_argument('-q', '--quantization', action='store_true',
                        help='Use a quantized version of the model (e.g. 4bits)')

    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed to help reproducibility')
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")
    args = parser.parse_args()
    return args


def create_prompt(sentence, k):
    '''
    Function for creating a prompt for zero or few-shot prompting.

    Add/modify the arguments as needed.

    Inputs:
        * sentence (str): A text string
        * k (int): Number of examples in k-shot prompting
    '''
    # TODO
    prompt = "Translate the following natural language questions into SQL queries.\n\n"
    
    # Few-shot examples
    if k > 0 and train_x is not None and train_y is not None:
        for i in range(min(k, len(train_x))):
            prompt += f"Question: {train_x[i]}\nSQL: {train_y[i]}\n\n"
    
    # Current query
    prompt += f"Question: {sentence}\nSQL:"
    
    return prompt


def exp_kshot(tokenizer, model, inputs, k):
    '''
    k-shot prompting experiments using the provided model and tokenizer. 
    This function generates SQL queries from text prompts and evaluates their accuracy.

    Add/modify the arguments and code as needed.

    Inputs:
        * tokenizer
        * model
        * inputs (List[str]): A list of text strings
        * k (int): Number of examples in k-shot prompting
    '''
    raw_outputs = []
    extracted_queries = []

    for i, sentence in tqdm(enumerate(inputs)):
        prompt = create_prompt(sentence, k) # Looking at the prompt may also help

        input_ids = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        outputs = model.generate(**input_ids, max_new_tokens=MAX_NEW_TOKENS) # You should set MAX_NEW_TOKENS
        response = tokenizer.decode(outputs[0]) # How does the response look like? You may need to parse it
        raw_outputs.append(response)

        # Extract the SQL query
        extracted_query = extract_sql_query(response)
        extracted_queries.append(extracted_query)
    return raw_outputs, extracted_queries



def eval_outputs(eval_x, eval_y, gt_path, model_path, gt_query_records, model_query_records):
    """
    Compute EM/F1 metrics from predicted SQL queries.

    Args:
        eval_x: list of NL queries
        eval_y: list of target SQL (optional)
        gt_path: path to gold SQL file (not strictly needed if records exist)
        model_path: path to save model-generated SQL
        gt_query_records: path to ground-truth records pickle
        model_query_records: path to model records pickle
    Returns:
        sql_em, record_em, record_f1, model_error_msgs, error_rate
    """
    # Load ground-truth records
    with open(gt_query_records, 'rb') as f:
        gt_records = pickle.load(f)

    # Load model records
    if os.path.exists(model_query_records):
        with open(model_query_records, 'rb') as f:
            model_records = pickle.load(f)
    else:
        model_records = {}  # will fill later

    sql_em = 0
    total = len(eval_x)
    record_em_count = 0
    record_f1_sum = 0
    model_error_msgs = []

    for i, query in enumerate(eval_x):
        pred_sql = model_records.get(i, "")  # predicted SQL
        gold_sql = gt_records.get(i, "")     # ground-truth SQL

        # Exact match for SQL string
        if pred_sql.strip() == gold_sql.strip():
            sql_em += 1

        # Compute record-level EM/F1 (assumes records stored as lists or sets)
        pred_record = model_records.get(i, [])
        gold_record = gt_records.get(i, [])

        if pred_record == gold_record:
            record_em_count += 1

        # Compute record F1
        pred_set = set(pred_record)
        gold_set = set(gold_record)
        if pred_set or gold_set:
            tp = len(pred_set & gold_set)
            fp = len(pred_set - gold_set)
            fn = len(gold_set - pred_set)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        else:
            f1 = 1.0  # both empty, perfect
        record_f1_sum += f1

        # Track errors if SQL execution failed (empty or None)
        if not pred_sql:
            model_error_msgs.append(f"Query {i} generated empty SQL")

    sql_em /= total
    record_em = record_em_count / total
    record_f1 = record_f1_sum / total
    error_rate = len(model_error_msgs) / total

    return sql_em, record_em, record_f1, model_error_msgs, error_rate


def initialize_model_and_tokenizer(model_name, to_quantize=False):
    '''
    Args:
        * model_name (str): Model name ("gemma" or "codegemma").
        * to_quantize (bool): Use a quantized version of the model (e.g. 4bits)
    
    To access to the model on HuggingFace, you need to log in and review the 
    conditions and access the model's content.
    '''
    if model_name == "gemma":
        model_id = "google/gemma-1.1-2b-it"
        tokenizer = GemmaTokenizerFast.from_pretrained(model_id)
        # Native weights exported in bfloat16 precision, but you can use a different precision if needed
        model = GemmaForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16, 
        ).to(DEVICE)
    elif model_name == "codegemma":
        model_id = "google/codegemma-7b-it"
        tokenizer = GemmaTokenizer.from_pretrained(model_id)
        if to_quantize:
            nf4_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4", # 4-bit quantization
            )
            model = AutoModelForCausalLM.from_pretrained(model_id,
                                                        torch_dtype=torch.bfloat16,
                                                        config=nf4_config).to(DEVICE)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id,
                                                        torch_dtype=torch.bfloat16).to(DEVICE)
    return tokenizer, model


def main():
    '''
    Note: this code serves as a basic template for the prompting task. You can but 
    are not required to use this pipeline.
    You can design your own pipeline, and you can also modify the code below.
    '''
    args = get_args()
    shot = args.shot
    ptype = args.ptype
    model_name = args.model
    to_quantize = args.quantization
    experiment_name = args.experiment_name

    set_random_seeds(args.seed)

    data_folder = 'data'
    train_x, train_y, dev_x, dev_y, test_x = load_prompting_data(data_folder)

    # Model and tokenizer
    tokenizer, model = initialize_model_and_tokenizer(model_name, to_quantize)

    for eval_split in ["dev", "test"]:
        eval_x, eval_y = (dev_x, dev_y) if eval_split == "dev" else (test_x, None)

        raw_outputs, extracted_queries = exp_kshot(tokenizer, model, eval_x, k)

        # Save raw SQL to results/
        os.makedirs("results", exist_ok=True)
        model_sql_path = os.path.join("results", f"{args.model}_{args.experiment_name}_{eval_split}.sql")
        with open(model_sql_path, "w", encoding="utf-8") as f:
            for q in extracted_queries:
                f.write(q + "\n")

        # You can add any post-processing if needed

        # Compute records 
        model_record_path = os.path.join("records", f"{args.model}_{args.experiment_name}_{eval_split}.pkl")
        os.makedirs("records", exist_ok=True)
        compute_records(extracted_queries, model_record_path)  # fills the pickle with record-level info


        gt_query_records = f"records/{eval_split}_gt_records.pkl"
        gt_sql_path = os.path.join(f'data/{eval_split}.sql')
        gt_record_path = os.path.join(f'records/{eval_split}_gt_records.pkl')
        model_sql_path = os.path.join(f'results/gemma_{experiment_name}_dev.sql')
        model_record_path = os.path.join(f'records/gemma_{experiment_name}_dev.pkl')
        sql_em, record_em, record_f1, model_error_msgs, error_rate = eval_outputs(
            eval_x, eval_y,
            gt_path=gt_sql_path,
            model_path=model_sql_path,
            gt_query_records=gt_query_records,
            model_query_records=model_record_path
        )
        print(f"{eval_split} set results: ")
        print(f"Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}")
        print(f"{eval_split} set results: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

        # Save results
        # You can for instance use the `save_queries_and_records` function

        # Save logs
        log_path = os.path.join("logs", f"{args.model}_{args.experiment_name}_{eval_split}.txt")
        os.makedirs("logs", exist_ok=True)
        save_logs(log_path, sql_em, record_em, record_f1, model_error_msgs)


if __name__ == "__main__":
    main()