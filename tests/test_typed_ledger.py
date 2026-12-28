import pytest

from stebench.environment import ExecutionEnvironment
from stebench.policies import DecisionKind, PrimitivePolicy
from stebench.typed_ledger import (
    RuntimeLedger,
    TypedLedger,
    accepted_calls_are_semantically_sound,
    execute_recovery_plan,
)
from stebench.types import (
    ParameterSpec,
    PrimitiveType,
    SemanticType,
    SchemaCondition,
    TaskFamily,
    TaskInstance,
    ToolCall,
    ToolSpec,
    ValueRecord,
)


CUSTOMER_ID = SemanticType("CustomerID", PrimitiveType.STRING)
ORDER_ID = SemanticType("OrderID", PrimitiveType.STRING)
RETURN_ID = SemanticType("ReturnID", PrimitiveType.STRING)
USD_CENT = SemanticType(
    "Money[USD-cent]", PrimitiveType.NUMBER, dimension="money", unit="USD-cent"
)
USD = SemanticType(
    "Money[USD]", PrimitiveType.NUMBER, dimension="money", unit="USD"
)
RECEIPT_VALUE = SemanticType("ReceiptValue", PrimitiveType.NUMBER)


def _return_tool() -> ToolSpec:
    return ToolSpec(
        name="create_return",
        description="Create a return for an order.",
        parameters=(ParameterSpec("order_id", ORDER_ID),),
        output_name="return_id",
        output_type=RETURN_ID,
        operation="format",
    )


def _charge_tool() -> ToolSpec:
    return ToolSpec(
        name="charge",
        description="Charge an amount in US dollars.",
        parameters=(ParameterSpec("amount_usd", USD),),
        output_name="receipt_value",
        output_type=RECEIPT_VALUE,
        operation="scale",
        operation_args={"factor": 2.0, "precision": 12},
    )


def _cents_to_usd() -> ToolSpec:
    return ToolSpec(
        name="cents_to_usd",
        description="Convert US dollar cents to US dollars.",
        parameters=(ParameterSpec("amount_cents", USD_CENT),),
        output_name="amount_usd",
        output_type=USD,
        operation="scale",
        operation_args={"factor": 0.01, "precision": 12},
    )


def test_runtime_ledger_registers_observed_values_without_overwrite() -> None:
    record = ValueRecord("order", "order-7", ORDER_ID, "find_order")
    ledger = RuntimeLedger()

    ledger.register(record)

    assert ledger.get("order") is record
    assert ledger.find_by_value("order-7") == (record,)
    with pytest.raises(ValueError, match="already registered"):
        ledger.register(record)


def test_typed_ledger_accepts_exact_match_and_soundness_is_checkable() -> None:
    record = ValueRecord("order", "order-7", ORDER_ID, "find_order")
    ledger = RuntimeLedger((record,))
    call = ToolCall("create_return", {"order_id": "order-7"})

    decision = TypedLedger().evaluate(
        _return_tool(), call, ledger, {"order_id": "order"}
    )

    assert decision.kind is DecisionKind.ACCEPT
    assert accepted_calls_are_semantically_sound(_return_tool(), decision, ledger)


def test_primitive_acceptance_does_not_falsely_claim_semantic_soundness() -> None:
    ledger = RuntimeLedger(
        (ValueRecord("customer", "customer-42", CUSTOMER_ID, "get_customer"),)
    )
    call = ToolCall("create_return", {"order_id": "customer-42"})
    primitive_decision = PrimitivePolicy().evaluate(_return_tool(), call)

    assert primitive_decision.accepted
    assert not accepted_calls_are_semantically_sound(
        _return_tool(), primitive_decision, ledger
    )


def test_unique_semantic_candidate_produces_safe_rebinding_plan() -> None:
    ledger = RuntimeLedger(
        (
            ValueRecord("customer", "customer-42", CUSTOMER_ID, "get_customer"),
            ValueRecord("order", "order-7", ORDER_ID, "find_order"),
        )
    )
    wrong_call = ToolCall("create_return", {"order_id": "customer-42"})

    decision = TypedLedger().evaluate(
        _return_tool(), wrong_call, ledger, {"order_id": "customer"}
    )

    assert decision.kind is DecisionKind.RECOVER
    assert decision.feedback[0].code == "safe_rebind"
    assert decision.recovery_plan is not None
    assert len(decision.recovery_plan.steps) == 1
    assert decision.recovery_plan.steps[0].materialize(ledger) == ToolCall(
        "create_return", {"order_id": "order-7"}
    )


def test_multiple_semantic_candidates_are_not_guessed() -> None:
    ledger = RuntimeLedger(
        (
            ValueRecord("customer", "customer-42", CUSTOMER_ID, "get_customer"),
            ValueRecord("order_a", "order-7", ORDER_ID, "find_order"),
            ValueRecord("order_b", "order-8", ORDER_ID, "find_order"),
        )
    )
    wrong_call = ToolCall("create_return", {"order_id": "customer-42"})

    decision = TypedLedger().evaluate(
        _return_tool(), wrong_call, ledger, {"order_id": "customer"}
    )

    assert decision.kind is DecisionKind.REJECT
    assert decision.feedback[0].code == "ambiguous_semantic_candidates"
    assert decision.feedback[0].candidates == ("order_a", "order_b")
    assert "refusing to guess" in decision.feedback[0].message


def test_explicit_unit_conversion_produces_conversion_and_final_call() -> None:
    cents = ValueRecord("price_cents", 1299, USD_CENT, "get_price")
    ledger = RuntimeLedger((cents,))
    wrong_call = ToolCall("charge", {"amount_usd": 1299})

    decision = TypedLedger((_cents_to_usd(),)).evaluate(
        _charge_tool(), wrong_call, ledger, {"amount_usd": "price_cents"}
    )

    assert decision.kind is DecisionKind.RECOVER
    assert decision.recovery_plan is not None
    conversion, final = decision.recovery_plan.steps
    assert conversion.materialize(ledger) == ToolCall(
        "cents_to_usd", {"amount_cents": 1299}
    )
    assert conversion.output_record_name is not None

    ledger.register(
        ValueRecord(
            conversion.output_record_name,
            12.99,
            USD,
            conversion.tool_name,
        )
    )
    assert final.materialize(ledger) == ToolCall("charge", {"amount_usd": 12.99})


def test_recovery_plan_executes_real_conversion_and_final_call() -> None:
    cents = ValueRecord("price_cents", 1299, USD_CENT, "initial")
    converter = _cents_to_usd()
    charge = _charge_tool()
    task = TaskInstance(
        pair_id="recovery-pair",
        task_id="recovery-pair:erased",
        family=TaskFamily.UNIT,
        condition=SchemaCondition.ERASED,
        depth=2,
        distractor_count=0,
        seed=1,
        prompt="Charge the amount.",
        tools=(converter, charge),
        initial_values=(cents,),
        reference_calls=(),
        target_name=charge.output_name,
        target_type=charge.output_type,
        target_value=25.98,
    )
    environment = ExecutionEnvironment(task)
    ledger = RuntimeLedger((cents,))
    decision = TypedLedger((converter,)).evaluate(
        charge,
        ToolCall("charge", {"amount_usd": 1299}),
        ledger,
        {"amount_usd": "price_cents"},
    )
    assert decision.recovery_plan is not None

    execution = execute_recovery_plan(decision.recovery_plan, environment, ledger)

    assert execution.completed
    assert len(execution.steps) == 2
    assert all(
        step.executed and step.validation.semantic_valid for step in execution.steps
    )
    assert execution.steps[0].output is not None
    assert execution.steps[0].output.value == pytest.approx(12.99)
    assert execution.final_output is not None
    assert execution.final_output.value == pytest.approx(25.98)


def test_no_registered_conversion_path_is_rejected() -> None:
    ledger = RuntimeLedger(
        (ValueRecord("price_cents", 1299, USD_CENT, "get_price"),)
    )
    wrong_call = ToolCall("charge", {"amount_usd": 1299})

    decision = TypedLedger().evaluate(
        _charge_tool(), wrong_call, ledger, {"amount_usd": "price_cents"}
    )

    assert decision.kind is DecisionKind.REJECT
    assert decision.feedback[0].code == "no_semantic_recovery"
