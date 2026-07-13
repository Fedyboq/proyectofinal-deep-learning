"""Minimal student policy template.

This template is configured to use the high-performance dynamic CoordinatingAgent.
"""

from __future__ import annotations

from policies.coordinating_agent import StudentAgent as CoordinatingStudentAgent

class StudentAgent(CoordinatingStudentAgent):
    """Student agent mapping for the Overcooked-AI competition evaluation."""
    def __init__(self, config=None):
        super().__init__(config)
