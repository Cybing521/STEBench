import pytest

from stebench.policies import DecisionKind, PrimitivePolicy, RejectOnlyGuard
from stebench.typed_ledger import RuntimeLedger
from stebench.types import (
    ParameterSpec,
    PrimitiveType,
    SemanticType,
    ToolCall,
    ToolSpec,
    ValueRecord,
)


CUSTOMER_ID = SemanticType("CustomerID", PrimitiveType.STRING)
ORDER_ID = SemanticType("OrderID", PrimitiveType.STRING)


def _return_tool() -> ToolSpec:
    return ToolSpec(
        name="create_return",
        description="Create a return for an order.",
        parameters=(ParameterSpec("order_id", ORDER_ID),),
        output_name="return_id",
        output_type=SemanticType("ReturnID", PrimitiveType.STRING),
        operation="format",
    )


def test_primitive_policy_accepts_wrong_nominal_type() -> None:
    call = ToolCall("create_return", {"order_id": "customer-42"})

    decision = PrimitivePolicy().evaluate(_return_tool(), call)

    assert decision.kind is DecisionKind.ACCEPT


def test_primitive_policy_rejects_wrong_raw_type() -> None:
    call = ToolCall("create_return", {"order_id": 42})

    decision = PrimitivePolicy().evaluate(_return_tool(), call)

    assert decision.kind is DecisionKind.REJECT
    assert decision.feedback[0].code == "primitive_type_mismatch"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_primitive_policy_rejects_non_finite_json_numbers(value: float) -> None:
    usd = SemanticType("Money[USD]", PrimitiveType.NUMBER, "money", "USD")
    tool = ToolSpec(
        name="charge",
        description="Charge an amount.",
        parameters=(ParameterSpec("amount", usd),),
        output_name="receipt",
        output_type=ORDER_ID,
        operation="identity",
    )

    decision = PrimitivePolicy().evaluate(tool, ToolCall("charge", {"amount": value}))

    assert decision.kind is DecisionKind.REJECT
    assert decision.feedback[0].code == "primitive_type_mismatch"


def test_reject_only_guard_returns_structured_nominal_rejection() -> None:
    ledger = RuntimeLedger(
        (ValueRecord("customer", "customer-42", CUSTOMER_ID, "get_customer"),)
    )
    call = ToolCall("create_return", {"order_id": "customer-42"})

    decision = RejectOnlyGuard().evaluate(
        _return_tool(), call, ledger, {"order_id": "customer"}
    )

    assert decision.kind is DecisionKind.REJECT
    assert decision.feedback[0].code == "semantic_type_mismatch"
    assert decision.feedback[0].expected_type is ORDER_ID
    assert decision.feedback[0].observed_type is CUSTOMER_ID


def test_reject_only_guard_accepts_legitimate_call() -> None:
    ledger = RuntimeLedger(
        (ValueRecord("order", "order-7", ORDER_ID, "find_order"),)
    )
    call = ToolCall("create_return", {"order_id": "order-7"})

    decision = RejectOnlyGuard().evaluate(
        _return_tool(), call, ledger, {"order_id": "order"}
    )

    assert decision.kind is DecisionKind.ACCEPT
    assert decision.call == call


def test_guard_refuses_ambiguous_raw_value_provenance() -> None:
    ledger = RuntimeLedger(
        (
            ValueRecord("customer", "000042", CUSTOMER_ID, "get_customer"),
            ValueRecord("order", "000042", ORDER_ID, "find_order"),
        )
    )
    call = ToolCall("create_return", {"order_id": "000042"})

    decision = RejectOnlyGuard().evaluate(_return_tool(), call, ledger)

    assert decision.kind is DecisionKind.REJECT
    assert decision.feedback[0].code == "ambiguous_value_provenance"
    assert decision.feedback[0].candidates == ("customer", "order")
