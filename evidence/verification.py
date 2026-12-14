"""Compatibility wrapper delegating legacy verification to medisphere_evidence."""

from medisphere_evidence.gate import legacy_verify_evidence as verify_evidence

__all__ = ["verify_evidence"]
