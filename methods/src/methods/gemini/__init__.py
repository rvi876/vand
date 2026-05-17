"""Gemini-3-Pro OTS-VLM scoring for Kaputt retail track.

Lifted from the older vand-2026 retail scaffold (preprocessing + prompt + client),
trimmed down to Gemini-only so we can iterate on prompting and image
preprocessing locally without GPU. Anthropic backend intentionally omitted —
add it back when ensembling.
"""
