import pandas as pd
import re

def capitalize_after_punctuation(text):
    if not isinstance(text, str):
        return text

    text = text.strip()

    # capitalize first letter of the line
    if len(text) > 0 and text[0].islower():
        text = text[0].upper() + text[1:]

    # capitalize after ., ?, or !
    text = re.sub(r'([\.!?]\s+)([a-z])', lambda m: m.group(1) + m.group(2).upper(), text)

    return text


input_path = "bookcorpus.csv"
output_path = "bookcorpus_cleaned.csv"

with open(output_path, "w", encoding="utf-8") as f_out:
    f_out.write("text\n")

    chunks = pd.read_csv(
        input_path,
        header=None,
        names=["text"],
        chunksize=10000,
        on_bad_lines='skip',
        encoding="utf-8"
    )

    for i, chunk in enumerate(chunks):
        chunk['text'] = chunk['text'].apply(capitalize_after_punctuation)
        chunk.to_csv(f_out, index=False, header=False)
        print(f"Processed chunk {i}")

print("Finished cleaning BookCorpus!")
