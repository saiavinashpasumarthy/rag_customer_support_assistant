"""
Unit Tests for RAG Customer Support Assistant
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from rag_app import LLMLayer
from hitl import HITLModule


def test_intent_detection():
    llm = LLMLayer()
    assert llm.detect_intent("How do I return a product?") == "faq"
    assert llm.detect_intent("I want to speak to a manager!") == "escalate"
    assert llm.detect_intent("The product is broken and not working") == "complaint"
    assert llm.detect_intent("baseball statistics") == "unknown"
    print("✓ test_intent_detection passed")


def test_hitl_escalation_triggers():
    hitl = HITLModule()

    # Low confidence → escalate
    should, reason = hitl.should_escalate("faq", 0.15, ["some chunk"], "test query")
    assert should is True
    assert "confidence" in reason.lower()

    # High confidence, good context → no escalation
    should, reason = hitl.should_escalate("faq", 0.85, ["good chunk with context"], "test")
    assert should is False

    # Explicit escalation intent → always escalate
    should, reason = hitl.should_escalate("escalate", 0.9, ["good chunk"], "test")
    assert should is True

    print("✓ test_hitl_escalation_triggers passed")


def test_mock_llm():
    llm = LLMLayer()
    # With context
    result = llm._mock_generate("What is the return policy?", "Returns within 30 days.")
    assert "answer" in result
    assert result["confidence"] > 0.0

    # Without context
    result = llm._mock_generate("random query", "")
    assert result["confidence"] < 0.3
    print("✓ test_mock_llm passed")


def test_ticket_system():
    from hitl import TicketSystem
    ts = TicketSystem()
    tid = ts.create_ticket(
        session_id="test-001",
        query="Test query",
        intent="complaint",
        escalation_reason="test",
        context_chunks=["chunk1"],
    )
    assert tid.startswith("TKT-")
    ticket = ts.get_ticket(tid)
    assert ticket["status"] == "open"
    assert ticket["priority"] == "medium"

    ts.resolve_ticket(tid, "Human resolved this")
    ticket = ts.get_ticket(tid)
    assert ticket["status"] == "resolved"
    print("✓ test_ticket_system passed")


if __name__ == "__main__":
    print("Running tests...\n")
    test_intent_detection()
    test_hitl_escalation_triggers()
    test_mock_llm()
    test_ticket_system()
    print("\n✅ All tests passed!")
