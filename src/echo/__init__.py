"""ECHO background community search for MIRA-MEM.

Ported from sources/ECHO-anonymous (DMoE.py, StructuralTrackExtractor.py, Searcher.py, FME) in the one
configuration chosen on MemGallery: MIRA's TKG with episode and interaction-segment nodes, both speakers and
pronoun-like entities isolated, Long-CLIP features at ECHO's raw scale, seeds = the data vertices HSGM
matched to the planner's query hypergraph (top hypotheses searched separately), plus the segment of the most
similar memory photo for image questions.

Inference: echo.runtime.EchoBackground (MIRA runs it alongside factual retrieval for every answer).
Training: python -m echo label | seeds | train.
"""
DEFAULT_MODEL = "models/ECHO/memgallery-full20-v1"
