"""Mock CRM/database tool."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agentic_lab.tools.base import Tool, ToolError


class CRMCustomerInput(BaseModel):
    """Customer lookup request."""

    customer_name: str = Field(min_length=1)


class CRMCustomerOutput(BaseModel):
    """Customer profile returned by the mock CRM."""

    customer_name: str
    tier: str
    renewal_date: str
    health_score: int
    notes: list[str]


class MockCRMTool(Tool[CRMCustomerInput, CRMCustomerOutput]):
    """Deterministic CRM lookup tool."""

    name = "crm_lookup"
    description = "Look up a customer's account tier, renewal date, health, and notes."
    input_model = CRMCustomerInput
    output_model = CRMCustomerOutput

    def __init__(self) -> None:
        self._customers = {
            "acme": CRMCustomerOutput(
                customer_name="Acme Corp",
                tier="enterprise",
                renewal_date="2026-09-15",
                health_score=82,
                notes=["Expansion interest in analytics.", "Open support ticket resolved."],
            ),
            "globex": CRMCustomerOutput(
                customer_name="Globex",
                tier="growth",
                renewal_date="2026-07-01",
                health_score=61,
                notes=["Needs onboarding follow-up.", "Usage dropped last month."],
            ),
        }

    def run(self, args: CRMCustomerInput) -> CRMCustomerOutput:
        key = args.customer_name.lower().replace(" corp", "").strip()
        if key not in self._customers:
            raise ToolError(f"Customer not found: {args.customer_name}")
        return self._customers[key]
