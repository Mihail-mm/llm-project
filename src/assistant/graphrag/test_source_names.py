import json

import pytest

from assistant.graphrag.extraction import extract_chunk
from assistant.infra.schemas import Chunk
from assistant.infra.testing import FakeLLM


def extract(text, entities, relations):
    payload = {
        "entities": [{"type": kind, "name": name} for kind, name in entities],
        "relations": [
            {"subject_type": st, "subject": subject, "type": relation, "object_type": ot, "object": obj}
            for st, subject, relation, ot, obj in relations
        ],
    }
    return extract_chunk(Chunk("source.md#0", "source.md", text), FakeLLM([json.dumps(payload, ensure_ascii=False)]))


def test_report_does_not_gain_a_product_line_inferred_from_model_code():
    result = extract(
        "Витрина AR-220: отказал датчик температуры, ошибка E-14.",
        [("Model", "AR-220"), ("Component", "датчик температуры"), ("ProductLine", "Арктика")],
        [("Model", "AR-220", "FAILED", "Component", "датчик температуры"),
         ("Model", "AR-220", "BELONGS_TO", "ProductLine", "Арктика")],
    )
    assert {e.node_id for e in result.entities} == {"Model:AR-220", "Component:датчик температуры"}
    assert [r.type for r in result.relations] == ["FAILED"]
    assert result.dropped == 2


@pytest.mark.parametrize("supplier", ["ХолодКомплект", "ВентПром", "ГидроТех"])
def test_dictionary_supplier_absent_from_document_is_not_evidence(supplier):
    result = extract(
        "Установлена деталь P-1014.", [("Part", "P-1014"), ("Supplier", supplier)],
        [("Part", "P-1014", "SUPPLIED_BY", "Supplier", supplier)],
    )
    assert [e.node_id for e in result.entities] == ["Part:P-1014"]
    assert not result.relations and result.dropped == 2


@pytest.mark.parametrize(("name", "mention"), [
    ("Арктика", "Арктика"), ("Арктика", "Арктики"), ("Арктика", "АРКТИКЕ"),
    ("Арктика", "Арктикой"), ("Бриз", "Бриза"), ("Гольфстрим", "Гольфстримом"),
])
def test_explicit_product_line_case_forms_remain_grounded(name, mention):
    result = extract(
        f"Модель AR-220 относится к линейке «{mention}».",
        [("Model", "AR-220"), ("ProductLine", name)],
        [("Model", "AR-220", "BELONGS_TO", "ProductLine", name)],
    )
    assert len(result.relations) == 1 and result.relations[0].object.name == name
    assert result.dropped == 0


def test_multiple_explicit_suppliers_and_case_forms_are_retained():
    result = extract(
        "Деталь P-1014 поставляется ВентПромом, а P-1042 — ООО «ХолодКомплект».",
        [("Part", "P-1014"), ("Part", "P-1042"), ("Supplier", "ВентПром"), ("Supplier", "ХолодКомплект")],
        [("Part", "P-1014", "SUPPLIED_BY", "Supplier", "ВентПром"),
         ("Part", "P-1042", "SUPPLIED_BY", "Supplier", "ХолодКомплект")],
    )
    assert len(result.relations) == 2 and result.dropped == 0


@pytest.mark.parametrize(("kind", "name", "mention"), [
    ("ProductLine", "Арктика", "СубАрктика"),
    ("Supplier", "ХолодКомплект", "ХолодКомплектация"),
])
def test_substring_of_another_name_is_not_an_explicit_mention(kind, name, mention):
    result = extract(f"В документе указано название {mention}.", [(kind, name)], [])
    assert not result.entities and result.dropped == 1
