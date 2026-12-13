"""Optional concise generation variant.

Same retrieval and evaluator as ``configs/baseline.yaml``; the only difference is
``prompt_variant: concise``, which asks for a single short cited sentence.

Rationale: MultiHop-RAG reference answers are short (median 3 characters) while
the default prompt invites explanation, producing answers ~40x longer. Because
groundedness requires every statement to be supported, long answers fail far
more often. ALCE and later MultiHop-RAG work also instruct the model to answer
without explanation.

The default variant remains the frozen baseline; nothing changes unless a config
explicitly selects this one.
"""
