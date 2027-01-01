import argparse
import json

import pandas as pd

parser = argparse.ArgumentParser(description="Convert the Why-QA spreadsheet to SQuAD format")
parser.add_argument("--input", default="data/relations_whyqa_ann-v7-share.xlsx")
parser.add_argument("--output", default="data/squad_format_dataset.json")
parser.add_argument("--max-files", type=int, default=None, help="only use the first N note files")
args = parser.parse_args()

df = pd.read_excel(args.input)

squad_format = {"version": "v1.0", "data": []}

# one SQuAD entry per note file
for i, (title, group) in enumerate(df.groupby("FileName")):
    if args.max_files is not None and i >= args.max_files:
        break

    paragraphs = []
    for _, row in group.iterrows():
        question = row["DerivedQuestion"]
        paragraphs.append({
            "context": row["SentenceText"],
            "qas": [{
                "id": f"{title}_{row['LineNumber']}_{question}",
                "question": question,
                "answers": [{
                    "text": str(row["Answer"]),
                    "answer_start": int(row["AnswerBegin"]),
                }],
                "is_impossible": False,
            }],
        })

    squad_format["data"].append({"title": str(title), "paragraphs": paragraphs})

with open(args.output, "w") as f:
    json.dump(squad_format, f, indent=4)

print(f"Saved {len(squad_format['data'])} note files to {args.output}")
