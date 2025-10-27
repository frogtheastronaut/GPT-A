from datasets import load_dataset
import re

def clean_text(text):
    """
    cleans the input text.
    TODO: mplement more sophisticated cleaning if needed.
    """
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def stream_texts(dataset_name, subset=None, clean=True):
    """
	lazily streams text entries from a Hugging Face dataset.
    """
    ds = load_dataset(
        dataset_name,
        subset,
        split="train",
        streaming=True
    )

    for sample in ds:
        text = sample.get("text", "")
        if not isinstance(text, str) or not text.strip():
            continue
        if clean:
            text = clean_text(text)
        yield text