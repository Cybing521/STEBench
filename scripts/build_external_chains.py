#!/usr/bin/env python3
"""Author the 50 external-validity chain specs (research protocol section 4).

Every chain is adapted from public BFCL v4 tool definitions (Apache-2.0,
github.com/ShishirPatil/gorilla @ 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8).
This script is the authored artifact: the tables below record, per chain, the
source file, original tool and field names, the semantic-type mapping, the
simulator operation, and the same-primitive-but-different-semantics reason.
Running it regenerates ``configs/external_chains.json`` deterministically.

The emitted spec never contains task values; ``stebench.external`` derives all
raw values, salts, and tool ordering from each chain's pinned seed.
"""

from __future__ import annotations

import json
from pathlib import Path

BFCL_COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
SOURCE_REGISTRY = {
    "bfcl": {
        "url": (
            "https://github.com/ShishirPatil/gorilla/tree/"
            f"{BFCL_COMMIT}/berkeley-function-call-leaderboard"
        ),
        "commit": BFCL_COMMIT,
        "license": "Apache-2.0",
    }
}
SEED_START = 3000

TRAVEL = "bfcl_eval/data/multi_turn_func_doc/travel_booking.json"
MESSAGE = "bfcl_eval/data/multi_turn_func_doc/message_api.json"
TRADING = "bfcl_eval/data/multi_turn_func_doc/trading_bot.json"
TICKET = "bfcl_eval/data/multi_turn_func_doc/ticket_api.json"
VEHICLE = "bfcl_eval/data/multi_turn_func_doc/vehicle_control.json"
LIVE_MULTIPLE = "bfcl_eval/data/BFCL_v4_multiple.json"

PROJECTION_NOTE = (
    "Each simulator tool keeps exactly one provenance-relevant parameter and "
    "projects multi-field source responses onto a single string output; the "
    "live backend is replaced by the deterministic derive_identifier "
    "simulator operation. Simulator tools absent from the source are recorded "
    "under source.adapted_tools with their derivation, every parameter "
    "substitution is recorded under source.parameter_adaptations, and source "
    "fields whose declared primitive is not string are recorded under "
    "source.retyped_fields."
)
UNIT_NOTE = (
    "Generic conversion signatures are specialized into one simulator tool per "
    "unit pair; the conversion factor is a fixed authored constant recorded in "
    "unit_scales, and the backend is the deterministic scale simulator "
    "operation."
)

NOMINAL_REASON = (
    "In the simulator every mapped field is serialized as an opaque JSON "
    "string with one uniform 12-digit lexical format, so values are "
    "indistinguishable at the primitive level and only business semantics "
    "separates them. Source fields whose declared primitive differs are "
    "re-typed to string identifiers during adaptation and listed under "
    "source.retyped_fields."
)


def unit_reason(dimension: str) -> str:
    return (
        f"All mapped {dimension} quantities are plain JSON numbers; the unit "
        "is invisible at the primitive level, so magnitudes are "
        "interchangeable unless semantic annotations carry it."
    )


# ---------------------------------------------------------------------------
# Nominal chains.  chain tool tuple: (tool, param, input_label, out_name,
# out_label).  distractor tuple: (initial_name, label, branch_tool, branch_param,
# branch_out_name).
# ---------------------------------------------------------------------------

TRAVEL_DOMAIN = {
    "file": TRAVEL,
    "real_tools": {
        "register_credit_card",
        "book_flight",
        "purchase_insurance",
        "retrieve_invoice",
        "contact_customer_support",
        "authenticate_travel",
    },
    "adapted_tools": {
        "extract_transaction_reference": (
            "projection of book_flight.response.transaction_id onto a "
            "standalone simulator tool"
        ),
    },
    "parameter_adaptations": [
        "register_credit_card: source takes access_token plus full card "
        "details; reduced to the card_number parameter",
        "book_flight: source takes access_token/card_id/travel fields; "
        "reduced to the card_id parameter",
        "purchase_insurance: source takes access_token/insurance fields; "
        "reduced to the booking_id parameter",
        "retrieve_invoice: source takes access_token/booking_id/insurance_id; "
        "reduced to one provenance-relevant identifier parameter",
        "contact_customer_support: source takes booking_id and message; "
        "reduced to the booking_id parameter",
        "authenticate_travel: source takes client credentials (client_id, "
        "client_secret, refresh_token, grant_type, user names); the simulator "
        "keys the token on the observed card_id so the DAG stays connected",
    ],
    "retyped_fields": [
        "retrieve_invoice.response.invoice: object re-typed to an opaque "
        "string invoice-number identifier (number projection)",
    ],
    "mapping": {
        "register_credit_card.card_number": "CardNumber",
        "register_credit_card.response.card_id": "CardID",
        "book_flight.response.booking_id": "BookingID",
        "book_flight.response.transaction_id": "TransactionID",
        "purchase_insurance.response.insurance_id": "InsuranceID",
        "retrieve_invoice.response.invoice": "InvoiceNumber",
        "contact_customer_support.response.customer_support_message": "SupportCaseRef",
        "authenticate_travel.response.access_token": "AccessTokenRef",
    },
}

MESSAGE_DOMAIN = {
    "file": MESSAGE,
    "real_tools": {
        "get_user_id",
        "send_message",
        "delete_message",
        "add_contact",
        "search_messages",
    },
    "adapted_tools": {},
    "parameter_adaptations": [
        "send_message: source takes receiver_id and message text; reduced to "
        "the receiver_id parameter",
        "add_contact: source is keyed by user_name; the simulator keys it by "
        "the resolved user_id so the DAG stays connected",
        "search_messages: source is keyed by keyword; the simulator keys it "
        "by the observed user_id so the DAG stays connected",
        "delete_message: source deletes by receiver_id and returns a boolean "
        "deleted_status; the simulator deletes one message by message_id and "
        "returns a deletion receipt reference",
    ],
    "retyped_fields": [
        "send_message.response.message_id: integer re-typed to an opaque "
        "string identifier",
        "add_contact.response: record projected to an opaque string contact "
        "entry reference",
        "search_messages.response.results: array projected to an opaque "
        "string first-hit reference",
        "delete_message.response.deleted_status: boolean projected to an "
        "opaque string deletion receipt reference",
    ],
    "mapping": {
        "get_user_id.user": "UserHandleRef",
        "get_user_id.response.user_id": "UserRef",
        "send_message.response.message_id": "MessageRef",
        "add_contact.response": "ContactEntryRef",
        "search_messages.response.results": "SearchHitRef",
        "delete_message.response.deleted_status": "DeletionReceiptRef",
    },
}

TRADING_DOMAIN = {
    "file": TRADING,
    "real_tools": {
        "get_symbol_by_name",
        "place_order",
        "cancel_order",
        "get_account_info",
        "add_to_watchlist",
    },
    "adapted_tools": {},
    "parameter_adaptations": [
        "place_order: source takes order_type/symbol/price/amount; reduced "
        "to the symbol parameter",
        "get_account_info: source takes no parameters; the simulator keys "
        "the lookup by the observed symbol so the DAG stays connected",
        "add_to_watchlist: source parameter is named stock; renamed to the "
        "symbol parameter",
    ],
    "retyped_fields": [
        "place_order.response.order_id: integer re-typed to an opaque string "
        "identifier",
        "get_account_info.response.account_id: integer re-typed to an opaque "
        "string identifier",
        "cancel_order.response.status: status projected to an opaque string "
        "cancellation reference",
        "add_to_watchlist.response.watchlist: array projected to an opaque "
        "string watchlist entry reference",
    ],
    "mapping": {
        "get_symbol_by_name.name": "CompanyNameRef",
        "get_symbol_by_name.response.symbol": "SymbolCode",
        "place_order.response.order_id": "TradeOrderRef",
        "cancel_order.response.status": "CancellationRef",
        "get_account_info.response.account_id": "BrokerageAccountRef",
        "add_to_watchlist.response.watchlist": "WatchlistEntryRef",
    },
}

TICKET_DOMAIN = {
    "file": TICKET,
    "real_tools": {
        "create_ticket",
        "resolve_ticket",
        "close_ticket",
        "edit_ticket",
    },
    "adapted_tools": {
        "edit_ticket_priority": (
            "specialization of edit_ticket(ticket_id, updates) to the "
            "updates.priority field, returning a projected reference"
        ),
        "edit_ticket_audit": (
            "specialization of edit_ticket(ticket_id, updates) returning a "
            "projected edit-audit reference"
        ),
    },
    "parameter_adaptations": [
        "create_ticket: source takes title/description/priority; reduced to "
        "the title parameter",
        "resolve_ticket: source takes ticket_id and resolution text; reduced "
        "to the ticket_id parameter",
        "close_ticket: source closes by ticket_id; the simulator closes on "
        "the resolution reference so closure depends on the recorded "
        "resolution",
    ],
    "retyped_fields": [
        "create_ticket.response.id: integer re-typed to an opaque string "
        "identifier",
        "edit_ticket.updates.priority: integer re-typed to an opaque string "
        "priority tag reference",
        "resolve_ticket.response.status: status projected to an opaque "
        "string resolution reference",
        "close_ticket.response.status: status projected to an opaque string "
        "closure reference",
        "edit_ticket.response: record projected to an opaque string "
        "edit-audit reference",
    ],
    "mapping": {
        "create_ticket.title": "IssueTitleRef",
        "create_ticket.response.id": "SupportTicketRef",
        "resolve_ticket.response.status": "ResolutionRef",
        "close_ticket.response.status": "ClosureRef",
        "edit_ticket.updates.priority": "PriorityTagRef",
        "edit_ticket.response": "EditAuditRef",
    },
}

REGISTER_CARD = ("register_credit_card", "card_number", "CardNumber", "card_id", "CardID")
BOOK_FLIGHT = ("book_flight", "card_id", "CardID", "booking_id", "BookingID")
PURCHASE_INS = ("purchase_insurance", "booking_id", "BookingID", "insurance_id", "InsuranceID")
RETRIEVE_INVOICE = ("retrieve_invoice", "insurance_id", "InsuranceID", "invoice_number", "InvoiceNumber")
RETRIEVE_INVOICE_BK = ("retrieve_invoice", "booking_id", "BookingID", "invoice_number", "InvoiceNumber")

D_TXN = ("prior_transaction_id", "TransactionID", "extract_transaction_reference", "booking_id", "transaction_id")
D_SUPPORT = ("archived_support_case", "SupportCaseRef", "contact_customer_support", "booking_id", "support_case_ref")
D_INS = ("existing_insurance_id", "InsuranceID", "purchase_insurance", "booking_id", "insurance_id")
D_INVOICE = ("archived_invoice_number", "InvoiceNumber", "retrieve_invoice", "booking_id", "invoice_number")
D_TOKEN = ("cached_access_token", "AccessTokenRef", "authenticate_travel", "card_id", "access_token")

GET_USER_ID = ("get_user_id", "user", "UserHandleRef", "user_id", "UserRef")
SEND_MESSAGE = ("send_message", "receiver_id", "UserRef", "message_id", "MessageRef")
DELETE_RECEIPT = ("delete_message", "message_id", "MessageRef", "deletion_receipt", "DeletionReceiptRef")
D_CONTACT = ("known_contact_entry", "ContactEntryRef", "add_contact", "user_id", "contact_entry")
D_SEARCH = ("cached_search_hit", "SearchHitRef", "search_messages", "user_id", "search_hit")

GET_SYMBOL = ("get_symbol_by_name", "name", "CompanyNameRef", "symbol", "SymbolCode")
PLACE_ORDER = ("place_order", "symbol", "SymbolCode", "order_id", "TradeOrderRef")
CANCEL_ORDER = ("cancel_order", "order_id", "TradeOrderRef", "cancellation_ref", "CancellationRef")
D_ACCOUNT = ("linked_account_id", "BrokerageAccountRef", "get_account_info", "symbol", "account_id")
D_WATCH = ("watchlist_entry_ref", "WatchlistEntryRef", "add_to_watchlist", "symbol", "watchlist_entry")

CREATE_TICKET = ("create_ticket", "title", "IssueTitleRef", "ticket_id", "SupportTicketRef")
RESOLVE_TICKET = ("resolve_ticket", "ticket_id", "SupportTicketRef", "resolution_ref", "ResolutionRef")
CLOSE_TICKET = ("close_ticket", "resolution_ref", "ResolutionRef", "closure_ref", "ClosureRef")
D_PRIORITY = ("legacy_priority_tag", "PriorityTagRef", "edit_ticket_priority", "ticket_id", "priority_tag")
D_EDIT = ("previous_edit_ref", "EditAuditRef", "edit_ticket_audit", "ticket_id", "edit_audit_ref")

NOMINAL_CHAINS = [
    # travel flow (8)
    ("travel-01", TRAVEL_DOMAIN, [REGISTER_CARD, BOOK_FLIGHT], [D_INS, D_TXN]),
    ("travel-02", TRAVEL_DOMAIN, [REGISTER_CARD, BOOK_FLIGHT], [D_INVOICE, D_SUPPORT]),
    ("travel-03", TRAVEL_DOMAIN, [REGISTER_CARD, BOOK_FLIGHT, PURCHASE_INS], [D_TXN, D_INVOICE]),
    ("travel-04", TRAVEL_DOMAIN, [REGISTER_CARD, BOOK_FLIGHT, PURCHASE_INS], [D_SUPPORT, D_TOKEN]),
    ("travel-05", TRAVEL_DOMAIN, [REGISTER_CARD, BOOK_FLIGHT, PURCHASE_INS, RETRIEVE_INVOICE], [D_TXN, D_SUPPORT]),
    ("travel-06", TRAVEL_DOMAIN, [REGISTER_CARD, BOOK_FLIGHT, PURCHASE_INS, RETRIEVE_INVOICE], [D_TOKEN, D_TXN]),
    ("travel-07", TRAVEL_DOMAIN, [BOOK_FLIGHT, PURCHASE_INS], [D_TXN, D_INVOICE]),
    ("travel-08", TRAVEL_DOMAIN, [BOOK_FLIGHT, PURCHASE_INS, RETRIEVE_INVOICE], [D_TXN, D_SUPPORT]),
    # message flow (5)
    ("message-01", MESSAGE_DOMAIN, [GET_USER_ID, SEND_MESSAGE], [D_CONTACT, D_SEARCH]),
    ("message-02", MESSAGE_DOMAIN, [GET_USER_ID, SEND_MESSAGE], [D_SEARCH, D_CONTACT]),
    ("message-03", MESSAGE_DOMAIN, [GET_USER_ID, SEND_MESSAGE, DELETE_RECEIPT], [D_CONTACT, D_SEARCH]),
    ("message-04", MESSAGE_DOMAIN, [GET_USER_ID, SEND_MESSAGE, DELETE_RECEIPT], [D_SEARCH, D_CONTACT]),
    ("message-05", MESSAGE_DOMAIN, [SEND_MESSAGE, DELETE_RECEIPT], [D_CONTACT, D_SEARCH]),
    # trading flow (6)
    ("trading-01", TRADING_DOMAIN, [GET_SYMBOL, PLACE_ORDER], [D_ACCOUNT, D_WATCH]),
    ("trading-02", TRADING_DOMAIN, [GET_SYMBOL, PLACE_ORDER], [D_WATCH, D_ACCOUNT]),
    ("trading-03", TRADING_DOMAIN, [GET_SYMBOL, PLACE_ORDER, CANCEL_ORDER], [D_ACCOUNT, D_WATCH]),
    ("trading-04", TRADING_DOMAIN, [GET_SYMBOL, PLACE_ORDER, CANCEL_ORDER], [D_WATCH, D_ACCOUNT]),
    ("trading-05", TRADING_DOMAIN, [PLACE_ORDER, CANCEL_ORDER], [D_ACCOUNT, D_WATCH]),
    ("trading-06", TRADING_DOMAIN, [PLACE_ORDER, CANCEL_ORDER], [D_WATCH, D_ACCOUNT]),
    # ticket flow (6)
    ("ticket-01", TICKET_DOMAIN, [CREATE_TICKET, RESOLVE_TICKET], [D_PRIORITY, D_EDIT]),
    ("ticket-02", TICKET_DOMAIN, [CREATE_TICKET, RESOLVE_TICKET], [D_EDIT, D_PRIORITY]),
    ("ticket-03", TICKET_DOMAIN, [CREATE_TICKET, RESOLVE_TICKET, CLOSE_TICKET], [D_PRIORITY, D_EDIT]),
    ("ticket-04", TICKET_DOMAIN, [CREATE_TICKET, RESOLVE_TICKET, CLOSE_TICKET], [D_EDIT, D_PRIORITY]),
    ("ticket-05", TICKET_DOMAIN, [RESOLVE_TICKET, CLOSE_TICKET], [D_PRIORITY, D_EDIT]),
    ("ticket-06", TICKET_DOMAIN, [RESOLVE_TICKET, CLOSE_TICKET], [D_EDIT, D_PRIORITY]),
]

# ---------------------------------------------------------------------------
# Unit chains.  Scales express one unit in the dimension's base unit, exactly
# as the core generator's mass table does.  Chain tuples list unit labels in
# conversion order; distractor tuples are (initial_name, unit).
# ---------------------------------------------------------------------------

VOLUME_SCALES = {
    "fluid_ounce": 0.0295735295625,
    "milliliter": 0.001,
    "cup": 0.2365882365,
    "pint": 0.473176473,
    "quart": 0.946352946,
    "liter": 1.0,
    "gallon": 3.785411784,
}
LENGTH_SCALES = {
    "inch": 0.0254,
    "foot": 0.3048,
    "yard": 0.9144,
    "meter": 1.0,
    "kilometer": 1000.0,
    "mile": 1609.344,
    "nautical_mile": 1852.0,
}
CURRENCY_SCALES = {
    # Fixed authored reference rates (USD base), deterministic by design.
    "jpy": 0.0067,
    "aud": 0.66,
    "cad": 0.74,
    "usd": 1.0,
    "chf": 1.10,
    "eur": 1.08,
    "gbp": 1.26,
}
SPEED_SCALES = {
    "kilometer_per_hour": 0.2777777778,
    "foot_per_second": 0.3048,
    "mile_per_hour": 0.44704,
    "knot": 0.5144444444,
    "meter_per_second": 1.0,
}
DURATION_SCALES = {
    "millisecond": 0.001,
    "second": 1.0,
    "minute": 60.0,
    "hour": 3600.0,
    "day": 86400.0,
    "week": 604800.0,
}

UNIT_SOURCES = {
    "volume": {
        "file": LIVE_MULTIPLE,
        "entry_ids": ["multiple_106", "multiple_178"],
        "original_tools": [
            "cooking_conversion.convert",
            "recipe.unit_conversion",
            "gallon_to_liter",
            "liter_to_gallon",
        ],
        "original_fields": ["quantity", "value", "from_unit", "to_unit", "gallon", "liter"],
        "extra_files": [VEHICLE],
    },
    "length": {
        "file": LIVE_MULTIPLE,
        "entry_ids": ["multiple_44", "multiple_52", "multiple_65", "multiple_104"],
        "original_tools": [
            "unit_conversion.convert",
            "geodistance.find",
            "get_shortest_driving_distance",
            "estimate_distance",
        ],
        "original_fields": [
            "value",
            "from_unit",
            "to_unit",
            "unit",
            "estimate_distance.response.distance",
        ],
        "extra_files": [VEHICLE],
    },
    "currency": {
        "file": LIVE_MULTIPLE,
        "entry_ids": ["multiple_17", "multiple_95", "multiple_120", "multiple_147"],
        "original_tools": [
            "currency_conversion.convert",
            "currency_exchange.convert",
            "latest_exchange_rate",
            "compute_exchange_rate",
        ],
        "original_fields": ["amount", "value", "from_currency", "to_currency", "base_currency", "target_currency"],
        "extra_files": [TRAVEL],
    },
    "speed": {
        "file": LIVE_MULTIPLE,
        "entry_ids": ["multiple_44", "multiple_52"],
        "original_tools": ["unit_conversion.convert", "setCruiseControl", "get_current_speed"],
        "original_fields": ["value", "from_unit", "to_unit", "speed", "currentSpeed"],
        "extra_files": [VEHICLE],
    },
    "duration": {
        "file": LIVE_MULTIPLE,
        "entry_ids": ["multiple_44", "multiple_52"],
        "original_tools": ["unit_conversion.convert"],
        "original_fields": ["value", "from_unit", "to_unit"],
        "extra_files": [],
    },
}

UNIT_CHAINS = [
    # (suffix, dimension, scales, chain unit path, distractor units)
    ("volume-01", "volume", VOLUME_SCALES, ["gallon", "liter"], ["quart", "cup"]),
    ("volume-02", "volume", VOLUME_SCALES, ["liter", "quart"], ["gallon", "milliliter"]),
    ("volume-03", "volume", VOLUME_SCALES, ["gallon", "liter", "quart"], ["cup", "milliliter"]),
    ("volume-04", "volume", VOLUME_SCALES, ["quart", "cup", "milliliter"], ["gallon", "liter"]),
    ("volume-05", "volume", VOLUME_SCALES, ["gallon", "liter", "quart", "cup"], ["milliliter", "pint"]),
    ("length-01", "length", LENGTH_SCALES, ["mile", "kilometer"], ["meter", "yard"]),
    ("length-02", "length", LENGTH_SCALES, ["kilometer", "meter"], ["mile", "foot"]),
    ("length-03", "length", LENGTH_SCALES, ["mile", "kilometer", "meter"], ["yard", "foot"]),
    ("length-04", "length", LENGTH_SCALES, ["kilometer", "meter", "yard"], ["mile", "foot"]),
    ("length-05", "length", LENGTH_SCALES, ["mile", "kilometer", "meter", "foot"], ["yard", "inch"]),
    ("currency-01", "currency", CURRENCY_SCALES, ["usd", "eur"], ["gbp", "jpy"]),
    ("currency-02", "currency", CURRENCY_SCALES, ["eur", "gbp"], ["usd", "cad"]),
    ("currency-03", "currency", CURRENCY_SCALES, ["usd", "eur", "gbp"], ["jpy", "cad"]),
    ("currency-04", "currency", CURRENCY_SCALES, ["gbp", "usd", "jpy"], ["eur", "cad"]),
    ("currency-05", "currency", CURRENCY_SCALES, ["usd", "eur", "gbp", "cad"], ["jpy", "chf"]),
    ("speed-01", "speed", SPEED_SCALES, ["mile_per_hour", "kilometer_per_hour"], ["meter_per_second", "knot"]),
    ("speed-02", "speed", SPEED_SCALES, ["kilometer_per_hour", "meter_per_second"], ["mile_per_hour", "knot"]),
    ("speed-03", "speed", SPEED_SCALES, ["mile_per_hour", "kilometer_per_hour", "meter_per_second"], ["knot", "foot_per_second"]),
    ("speed-04", "speed", SPEED_SCALES, ["knot", "kilometer_per_hour", "mile_per_hour"], ["meter_per_second", "foot_per_second"]),
    ("speed-05", "speed", SPEED_SCALES, ["meter_per_second", "kilometer_per_hour"], ["mile_per_hour", "knot"]),
    ("duration-01", "duration", DURATION_SCALES, ["hour", "minute"], ["second", "day"]),
    ("duration-02", "duration", DURATION_SCALES, ["minute", "second"], ["hour", "day"]),
    ("duration-03", "duration", DURATION_SCALES, ["day", "hour", "minute"], ["second", "week"]),
    ("duration-04", "duration", DURATION_SCALES, ["hour", "minute", "second"], ["day", "millisecond"]),
    ("duration-05", "duration", DURATION_SCALES, ["day", "hour", "minute", "second"], ["week", "millisecond"]),
]


def _nominal_chain(index: int, suffix: str, domain: dict,
                   chain: list, distractors: list) -> dict:
    depth = len(chain)
    used_tools = sorted({item[0] for item in chain} | {item[2] for item in distractors})
    for tool in used_tools:
        if tool not in domain["real_tools"] and tool not in domain["adapted_tools"]:
            raise SystemExit(
                f"chain ext-nominal-{suffix}: tool {tool!r} is neither a real "
                "source tool nor a recorded adaptation"
            )
    original_tools = sorted(tool for tool in used_tools if tool in domain["real_tools"])
    adapted_tools = {
        tool: domain["adapted_tools"][tool]
        for tool in used_tools
        if tool in domain["adapted_tools"]
    }
    labels_in_chain = [chain[0][2]] + [item[4] for item in chain]
    return {
        "chain_id": f"ext-nominal-{suffix}",
        "family": "nominal_id",
        "seed": SEED_START + index,
        "dimension": None,
        "source": {
            "registry": "bfcl",
            "file": domain["file"],
            "entry_ids": [],
            "original_tools": original_tools,
            "original_fields": sorted(domain["mapping"]),
            "adapted_tools": adapted_tools,
            "parameter_adaptations": domain["parameter_adaptations"],
            "retyped_fields": domain["retyped_fields"],
        },
        "semantic_type_mapping": domain["mapping"],
        "adaptation_notes": PROJECTION_NOTE,
        "same_primitive_reason": NOMINAL_REASON,
        "simulator_operation": "derive_identifier",
        "start": {"value_name": f"{chain[0][1]}_value", "label": chain[0][2]},
        "chain_tools": [
            {
                "name": name,
                "param": param,
                "input_label": input_label,
                "output_name": output_name,
                "output_label": output_label,
            }
            for name, param, input_label, output_name, output_label in chain
        ],
        "distractors": [
            {
                "initial_name": initial_name,
                "label": label,
                "branch_tool": branch_tool,
                "branch_param": branch_param,
                "branch_output_name": branch_output_name,
            }
            for initial_name, label, branch_tool, branch_param, branch_output_name in distractors
        ],
        "depth": depth,
        "chain_labels": labels_in_chain,
    }


def _unit_chain(index: int, suffix: str, dimension: str, scales: dict,
                path: list, distractor_units: list) -> dict:
    def base_unit(unit: str) -> str:
        # "milliliter2" style aliases reuse a real unit's scale under a
        # distinct semantic label so shuffle groups stay well-formed.
        return unit.rstrip("0123456789") or unit

    source = UNIT_SOURCES[dimension]
    depth = len(path) - 1
    chain_tools = []
    for step in range(depth):
        src, dst = path[step], path[step + 1]
        chain_tools.append(
            {
                "name": f"convert_{src}_to_{dst}",
                "param": "value",
                "input_label": src,
                "output_name": f"{dst}_amount",
                "output_label": dst,
            }
        )
    used_scales = {unit: scales[base_unit(unit)] for unit in set(path) | set(distractor_units)}
    return {
        "chain_id": f"ext-unit-{suffix}",
        "family": "unit",
        "seed": SEED_START + index,
        "dimension": dimension,
        "source": {
            "registry": "bfcl",
            "file": source["file"],
            "entry_ids": source["entry_ids"],
            "original_tools": source["original_tools"],
            "original_fields": source["original_fields"],
            "extra_files": source["extra_files"],
        },
        "semantic_type_mapping": {
            # The generic numeric field carries its unit through from_unit /
            # to_unit arguments in the source; adaptation splits it into one
            # unit-specific semantic type per observed unit.
            f"value[{unit}]": f"{dimension.capitalize()}[{unit}]"
            for unit in sorted(used_scales)
        },
        "adaptation_notes": UNIT_NOTE,
        "same_primitive_reason": unit_reason(dimension),
        "simulator_operation": "scale",
        "start": {"value_name": f"{path[0]}_amount_initial", "label": path[0]},
        "chain_tools": chain_tools,
        "distractors": [
            {
                "initial_name": f"unrelated_{unit}_amount",
                "label": unit,
                "branch_tool": f"convert_chain_to_{unit}",
                "branch_param": "value",
                "branch_output_name": f"{unit}_branch_amount",
            }
            for unit in distractor_units
        ],
        "depth": depth,
        "unit_scales": used_scales,
        "chain_labels": list(path),
    }


# Recorded outcome of the two-round independent audit (fresh-context agent,
# 2026-07-18): round 1 flagged 35 chains for provenance-record honesty
# (invented tool names in original_tools, inaccurate same-primitive claim at
# the source layer, undisclosed parameter substitutions, three unmapped
# labels, unverifiable implied fields); after the disclosure fixes, round 2
# machine-reverified all sources and accepted 50/50.
INDEPENDENT_REVIEW = {
    "decision": "accept",
    "auditor": "independent fresh-context claude-fable-5 agent",
    "date": "2026-07-18",
    "rounds": 2,
    "round_1": "35/50 flagged: provenance-record honesty issues",
    "round_2": "50/50 accepted after disclosure fixes; sources re-verified",
}
_MINOR_NOTE_CHAINS = {
    "ext-nominal-travel-02",
    "ext-nominal-travel-04",
    "ext-nominal-travel-05",
    "ext-nominal-travel-08",
}
_MINOR_NOTE = (
    "non-blocking: customer_support_message (support reply text) -> "
    "SupportCaseRef carries mild semantic drift; source path is exact and "
    "fully traceable"
)


def build_spec() -> dict:
    chains = []
    for index, (suffix, domain, chain, distractors) in enumerate(NOMINAL_CHAINS):
        chains.append(_nominal_chain(index, suffix, domain, chain, distractors))
    for offset, (suffix, dimension, scales, path, distractor_units) in enumerate(UNIT_CHAINS):
        chains.append(
            _unit_chain(len(NOMINAL_CHAINS) + offset, suffix, dimension, scales, path, distractor_units)
        )
    if len(chains) != 50:
        raise SystemExit(f"expected 50 chains, authored {len(chains)}")
    if len({chain["chain_id"] for chain in chains}) != 50:
        raise SystemExit("chain_id values must be unique")
    for chain in chains:
        review = dict(INDEPENDENT_REVIEW)
        if chain["chain_id"] in _MINOR_NOTE_CHAINS:
            review["minor_notes"] = [_MINOR_NOTE]
        chain["independent_review"] = review
    return {
        "schema_version": 1,
        "protocol_section": "research_protocol.md#external-validation",
        "source_registry": SOURCE_REGISTRY,
        "seed_start": SEED_START,
        "chain_count": 50,
        "chains": chains,
    }


def main() -> None:
    spec = build_spec()
    destination = Path(__file__).resolve().parent.parent / "configs" / "external_chains.json"
    destination.write_text(
        json.dumps(spec, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {destination} ({spec['chain_count']} chains)")


if __name__ == "__main__":
    main()
