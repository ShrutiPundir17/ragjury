"""Shared pytest fixtures.

Unit tests never call a real LLM: the FakeLLM, a temporary run store and the mini corpus
are added here as the phases that need them land.
"""
