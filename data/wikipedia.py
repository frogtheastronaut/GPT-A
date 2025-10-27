from .load_dataset import stream_texts

class WikipediaSession:
    def __init__(self, dataset_name="wikimedia/wikipedia", subset="20231101.en"):
        self.dataset_name = dataset_name
        self.subset = subset
        self.gen = stream_texts(self.dataset_name, self.subset)

    def __exit__(self, exc_type, exc_value, traceback):
        if self.gen:
            self.gen.close()

    def next(self):
        if self.gen is None:
            print("[WIKIPEDIA] No active session")
            return None
        return next(self.gen)
    def close(self):
        if self.gen:
            self.gen.close()
            self.gen = None
