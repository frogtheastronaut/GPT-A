from .load_dataset import stream_texts

class BookCorpusSession:
    def __init__(self, dataset_name="frogd51/bookcorpus-M"):
        self.dataset_name = dataset_name
        self.gen = stream_texts(self.dataset_name)

    def __exit__(self, exc_type, exc_value, traceback):
        if self.gen:
            self.gen.close()

    def next(self):
        if self.gen is None:
            print("[BOOKCORPUS] No active session")
            return None
        return next(self.gen)
    def close(self):
        if self.gen:
            self.gen.close()
            self.gen = None