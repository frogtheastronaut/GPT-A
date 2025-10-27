import sys
from .bookcorpus import BookCorpusSession
from .wikipedia import WikipediaSession
__all__ = ["BookCorpusSession", "WikipediaSession"]

# only allow Python versions up to 3.12
if not sys.version_info[:2] <= (3, 12):
    raise RuntimeError(
        f"{__name__} cannot run on your Python version. Please downgrade to at least Python 3.12."
        f"You're running {sys.version.split()[0]}"
    )
