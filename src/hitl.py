"""
Human-in-the-Loop (HITL) Escalation Module
============================================
Handles: Ticket creation, agent notification, human response integration
"""

import uuid
import json
import time
from datetime import datetime
from typing import Optional
from pathlib import Path


class TicketSystem:
    """
    Simulated ticketing system for HITL escalation.
    In production: integrate with Zendesk, Freshdesk, Jira Service Desk, etc.
    """

    TICKET_FILE = "./data/tickets.json"

    def __init__(self):
        Path("./data").mkdir(exist_ok=True)
        self.tickets: dict = {}
        self._load()

    def _load(self):
        """Load existing tickets from disk."""
        p = Path(self.TICKET_FILE)
        if p.exists():
            try:
                self.tickets = json.loads(p.read_text())
            except Exception:
                self.tickets = {}

    def _save(self):
        """Persist tickets to disk."""
        Path(self.TICKET_FILE).write_text(json.dumps(self.tickets, indent=2))

    def create_ticket(
        self,
        session_id: str,
        query: str,
        intent: str,
        escalation_reason: str,
        context_chunks: list,
    ) -> str:
        """Create a new support ticket and return ticket ID."""
        ticket_id = f"TKT-{str(uuid.uuid4())[:6].upper()}"
        ticket = {
            "ticket_id": ticket_id,
            "session_id": session_id,
            "created_at": datetime.now().isoformat(),
            "status": "open",
            "priority": self._get_priority(intent),
            "original_query": query,
            "intent": intent,
            "escalation_reason": escalation_reason,
            "context_provided": context_chunks[:2],  # First 2 chunks for context
            "human_response": None,
            "resolved_at": None,
        }
        self.tickets[ticket_id] = ticket
        self._save()
        return ticket_id

    def _get_priority(self, intent: str) -> str:
        priority_map = {
            "escalate": "high",
            "complaint": "medium",
            "faq": "low",
            "unknown": "low",
        }
        return priority_map.get(intent, "low")

    def resolve_ticket(self, ticket_id: str, human_response: str) -> bool:
        """Mark a ticket as resolved with a human response."""
        if ticket_id not in self.tickets:
            return False
        self.tickets[ticket_id]["status"] = "resolved"
        self.tickets[ticket_id]["human_response"] = human_response
        self.tickets[ticket_id]["resolved_at"] = datetime.now().isoformat()
        self._save()
        return True

    def get_ticket(self, ticket_id: str) -> Optional[dict]:
        return self.tickets.get(ticket_id)

    def list_open_tickets(self) -> list:
        return [t for t in self.tickets.values() if t["status"] == "open"]


class HITLModule:
    """
    HITL orchestration: decides escalation, creates tickets, simulates human responses.

    Escalation triggers:
    1. Explicit user request ("speak to manager", "escalate")
    2. Low retrieval confidence (< 0.3)
    3. No relevant context found
    4. Complaint with negative sentiment
    5. Complex multi-part query

    Post-escalation flow:
    1. Ticket created in TicketSystem
    2. Notification sent to human agent (simulated)
    3. Human reviews ticket + original context
    4. Human response integrated back into conversation
    5. Ticket closed
    """

    LOW_CONFIDENCE_THRESHOLD = 0.30

    def __init__(self):
        self.ticket_system = TicketSystem()

    def should_escalate(
        self,
        intent: str,
        confidence: float,
        retrieved_chunks: list,
        query: str,
    ) -> tuple[bool, str]:
        """
        Returns (should_escalate: bool, reason: str)
        """
        if intent == "escalate":
            return True, "User explicitly requested human assistance"

        if confidence < self.LOW_CONFIDENCE_THRESHOLD:
            return True, f"Low retrieval confidence ({confidence:.2f} < {self.LOW_CONFIDENCE_THRESHOLD})"

        if not retrieved_chunks or all(len(c.strip()) < 10 for c in retrieved_chunks):
            return True, "No relevant context found in knowledge base"

        if intent == "complaint":
            negative_signals = ["angry", "furious", "terrible", "awful", "worst", "never again"]
            if any(s in query.lower() for s in negative_signals):
                return True, "High-negativity complaint detected"

        return False, ""

    def escalate(
        self,
        session_id: str,
        query: str,
        intent: str,
        reason: str,
        context_chunks: list,
    ) -> dict:
        """
        Execute escalation: create ticket, simulate human response.

        Returns:
            {
                "ticket_id": str,
                "response": str,
                "escalation_reason": str,
                "estimated_wait": str,
            }
        """
        # 1. Create ticket
        ticket_id = self.ticket_system.create_ticket(
            session_id=session_id,
            query=query,
            intent=intent,
            escalation_reason=reason,
            context_chunks=context_chunks,
        )
        print(f"[HITL] Ticket created: {ticket_id} (Priority: {self.ticket_system.get_ticket(ticket_id)['priority']})")

        # 2. Simulate agent notification
        self._notify_agent(ticket_id, intent)

        # 3. Simulate human response (production: wait for actual agent)
        human_response = self._simulate_agent_response(ticket_id, query, intent)

        # 4. Mark ticket as resolved
        self.ticket_system.resolve_ticket(ticket_id, human_response)

        return {
            "ticket_id": ticket_id,
            "response": human_response,
            "escalation_reason": reason,
            "estimated_wait": "24 hours (simulated: instant)",
        }

    def _notify_agent(self, ticket_id: str, intent: str):
        """Simulate agent notification (webhook / Slack / email in production)."""
        print(f"[HITL] 📧 Agent notification sent for ticket {ticket_id} (intent: {intent})")
        time.sleep(0.2)  # Simulate network call

    def _simulate_agent_response(self, ticket_id: str, query: str, intent: str) -> str:
        """Generate a simulated human agent response."""
        if intent == "escalate":
            return (
                f"Hello! A human support specialist has been assigned to your case (Ticket #{ticket_id}). "
                "We understand your concern and sincerely apologize for any inconvenience. "
                "Our specialist will reach out to you within 2 business hours via your registered email. "
                "If this is urgent, please call us at 1-800-555-0199."
            )
        elif intent == "complaint":
            return (
                f"Thank you for bringing this to our attention (Ticket #{ticket_id}). "
                "We take all customer feedback seriously. Our quality assurance team has been notified "
                "and will investigate the issue. You'll receive a follow-up within 24 hours. "
                "As a courtesy, we've applied a 10% discount to your next order."
            )
        else:
            return (
                f"Hi there! A human agent has reviewed your query (Ticket #{ticket_id}). "
                "Unfortunately, we couldn't find the specific information you're looking for in our "
                "automated knowledge base. A specialist will contact you within 24 hours with a "
                "comprehensive answer. Thank you for your patience!"
            )
