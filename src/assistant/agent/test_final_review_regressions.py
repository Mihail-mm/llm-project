"""Регрессии видимых кодов, количественных сказуемых и заголовков деталей."""

import pytest

from assistant.agent.agent import run_agent
from assistant.agent.grounding import unsupported
from assistant.infra.llm import LLMResponse, ToolCall
from assistant.infra.testing import FakeLLM

PART = "P-1042B"
PRICE = {"part_id": PART, "price_rub": 2630}
STOCK = {"part_id": PART, "warehouse": "Казань", "qty": 3}


def call(name, **args):
    return LLMResponse("", [ToolCall(name, name, args)])


@pytest.mark.parametrize("verb", ["составляет", "равна", "равняется"])
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("swapped", [False, True])
def test_predicates_preserve_numeric_roles_without_units(verb, linked, swapped):
    price, qty = ("три", "две тысячи шестьсот тридцать") if swapped else ("2630", "3")
    if linked:
        price, qty = f"[{price}](price)", f"[{qty}](stock)"
    answer = f"Цена P-1042B {verb} {price}, остаток P-1042B в Казани равен {qty}."
    assert bool(unsupported(answer, "Цена и остаток P-1042B в Казани?", [PRICE, STOCK])) == swapped


@pytest.mark.parametrize("confirm", [False, True])
@pytest.mark.parametrize("part", [PART, "P-1043"])
def test_hidden_link_target_cannot_authorize_order_part(confirm, part):
    calls = []
    args = {"part_id": part, "model": "AR-210", "warehouse": "Казань", "qty": 2}

    def create(**kwargs):
        calls.append(kwargs)
        return {"order_id": "SO-000001", **kwargs}

    result = run_agent(
        "Закажи 2 штуки [P-1042B](https://example.com/P-1043) для AR-210, склад Казань.",
        FakeLLM([call("create_service_order", **args), "В базе знаний не найдено."]),
        {"create_service_order": create}, confirm=confirm,
    )
    assert calls == ([args] if confirm and part == PART else [])
    assert result.needs_confirmation == (not confirm and part == PART)
    if part != PART:
        assert result.pending_action is None and result.steps[0].error


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_prices_are_scoped_to_markdown_part_headings(swapped, nested):
    prices = [PRICE, {"part_id": "P-1043", "price_rub": 700}]
    first, second = (700, 2630) if swapped else (2630, 700)
    child = "\n#### Цена\n" if nested else "\n"
    answer = f"### P-1042B{child}Цена: {first} руб.\n\n### P-1043{child}Цена: {second} руб."
    assert bool(unsupported(answer, "Цены P-1042B и P-1043?", prices)) == swapped


def test_heading_identity_resets_at_a_sibling_heading():
    answer = "### P-1042B\nЦена: 2630 руб.\n\n### Другие детали\nЦена: 2630 руб."
    assert unsupported(answer, "Цены P-1042B и P-1043?", [PRICE, {"part_id": "P-1043", "price_rub": 700}])


@pytest.mark.parametrize("repair", [False, True])
def test_agent_repairs_or_refuses_swapped_predicate_values(repair):
    wrong = "Цена P-1042B составляет [3](price), остаток P-1042B в Казани равен [2630](stock)."
    right = "Цена P-1042B составляет 2630, остаток P-1042B в Казани равен 3."
    llm = FakeLLM([call("get_price", part_id=PART), call("check_stock", part_id=PART, warehouse="Казань"),
                   wrong, right if repair else wrong])
    result = run_agent("Цена и остаток P-1042B в Казани?", llm,
                       {"get_price": lambda **args: PRICE, "check_stock": lambda **args: STOCK})
    assert result.refused == (not repair) and len(llm.requests) == 4
    if repair:
        assert result.answer == right


def test_agent_accepts_correct_prices_under_distinct_headings():
    answer = "### P-1042B\nЦена: 2630 руб.\n\n### P-1043\nЦена: 700 руб."
    llm = FakeLLM([call("get_price", part_id=PART), call("get_price", part_id="P-1043"), answer])
    result = run_agent(
        "Цены P-1042B и P-1043?", llm,
        {"get_price": lambda part_id: {"part_id": part_id, "price_rub": 2630 if part_id == PART else 700}},
    )
    assert result.answer == answer and not result.refused and len(llm.requests) == 3
