import os
import re
import pickle

def read_schema(schema_path):
    """
    Reads a .schema file and returns a dictionary of table_name -> list of columns.
    Example schema line: "table_name(col1, col2, col3)"
    """
    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"Schema file not found: {schema_path}")
    
    schema_dict = {}
    with open(schema_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "(" not in line:
                continue
            table_name, cols = line.split("(", 1)
            table_name = table_name.strip()
            cols = cols.rstrip(")").strip()
            col_list = [c.strip() for c in cols.split(",")]
            schema_dict[table_name] = col_list
    return schema_dict


def extract_sql_query(response):
    """
    Extract the SQL query from the model's response.
    Handles cases where the model outputs explanations or other text before/after SQL.
    Assumes the SQL starts with a keyword like SELECT, INSERT, UPDATE, DELETE, etc.
    """
    # Convert to uppercase to detect SQL keywords (without changing original case)
    pattern = r"(SELECT|INSERT|UPDATE|DELETE|WITH)\b.*"
    match = re.search(pattern, response, flags=re.IGNORECASE | re.DOTALL)
    if match:
        sql_query = match.group(0).strip()
    else:
        # fallback: take the whole response if pattern not found
        sql_query = response.strip()
    
    # Clean common artifacts
    sql_query = sql_query.rstrip(";")  # remove trailing semicolon
    return sql_query


def save_logs(output_path, sql_em, record_em, record_f1, error_msgs):
    """
    Save the logs of the experiment to a human-readable file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"SQL EM: {sql_em:.4f}\n")
        f.write(f"Record EM: {record_em:.4f}\n")
        f.write(f"Record F1: {record_f1:.4f}\n")
        f.write(f"Error rate: {len(error_msgs)} queries failed\n\n")
        f.write("Failed queries details:\n")
        for msg in error_msgs:
            f.write(f"{msg}\n")