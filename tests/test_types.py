from stebench.types import (
    ParameterSpec,
    PrimitiveType,
    SchemaCondition,
    SemanticType,
    ToolSpec,
)


def test_erased_schema_omits_semantic_annotations() -> None:
    customer_id = SemanticType("CustomerID", PrimitiveType.STRING)
    tool = ToolSpec(
        name="lookup",
        description="Resolve a customer.",
        parameters=(ParameterSpec("customer_id", customer_id),),
        output_name="customer_id",
        output_type=customer_id,
        operation="identity",
    )

    schema = tool.public_schema(SchemaCondition.ERASED)

    parameter = schema["inputSchema"]["properties"]["customer_id"]
    assert parameter["type"] == "string"
    assert "x-semantic-type" not in parameter


def test_shuffled_schema_keeps_consumer_contract_and_corrupts_producer_label() -> None:
    customer_id = SemanticType("CustomerID", PrimitiveType.STRING)
    tool = ToolSpec(
        name="lookup",
        description="Resolve a customer.",
        parameters=(ParameterSpec("customer_id", customer_id),),
        output_name="customer_id",
        output_type=customer_id,
        operation="identity",
    )

    schema = tool.public_schema(
        SchemaCondition.SHUFFLED, {"CustomerID": "OrderID"}
    )

    parameter = schema["inputSchema"]["properties"]["customer_id"]
    output = schema["outputSchema"]["properties"]["customer_id"]
    assert parameter["x-semantic-type"] == "CustomerID"
    assert output["x-semantic-type"] == "OrderID"
