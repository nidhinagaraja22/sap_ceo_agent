"""src package init.

This sets USE_TF=0 before any submodule (or langchain/transformers) is imported. The
Anaconda TensorFlow on this machine crashes the moment it is imported, and both transformers
and langchain try to load it unless told to stick to PyTorch. Putting the setting here covers
every "import src.module" and "python -m src.module", because Python loads this package first.
"""
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
