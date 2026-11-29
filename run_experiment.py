import csv
import json
import os
from model import generate_response

INPUT_PATH = os.path.join("data", "input.json")
OUTPUT_JSON_PATH = os.path.join("results", "output.json")
OUTPUT_CSV_PATH = os.path.join("results", "output.csv")
PROMPT_TYPES = ["baseline", "cot", "structured", "few_shot"]


def run_experiment() -> list[dict]:
    """Run batch inference on data/input.json and save results to JSON and CSV."""
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    for item in data:
        query_id = item.get("id")
        query = item["query"]

        for prompt_type in PROMPT_TYPES:
            print(f"[ID {query_id}] Running prompt_type='{prompt_type}'...")
            output = generate_response(query, prompt_type=prompt_type)
            results.append({"id": query_id, **output})

    os.makedirs("results", exist_ok=True)

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    fieldnames = ["id", "query", "response", "latency", "prompt_type"]
    with open(OUTPUT_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSelesai! {len(results)} hasil disimpan ke {OUTPUT_JSON_PATH} dan {OUTPUT_CSV_PATH}.")
    return results


if __name__ == "__main__":
    run_experiment()
