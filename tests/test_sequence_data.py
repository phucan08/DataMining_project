import pandas as pd

from src.sequence_data import contains, customer_sequences, restrict, support, top_products, write_sequence_arff

F = frozenset


def test_containment_needs_strictly_later_elements():
    sequence = [F("AB"), F("C"), F("AD")]
    assert contains(sequence, (F("A"), F("D")))
    assert contains(sequence, (F("AB"), F("A")))
    assert not contains(sequence, (F("C"), F("B")))
    assert not contains(sequence, (F("A"), F("B")))          # B only in the same invoice as the first A
    assert not contains(sequence, (F("AD"), F("A")))
    assert contains(sequence, (F("B"), F("C"), F("D")))
    assert not contains([], (F("A"),))


def test_support_counts_customers_not_occurrences():
    sequences = {"1": [F("A"), F("B"), F("B")], "2": [F("A"), F("A")], "3": []}
    assert support(sequences, (F("A"), F("B"))) == 1
    assert support(sequences, (F("A"),)) == 2


def test_sequences_are_ordered_and_bounded_in_time():
    baskets = pd.DataFrame({
        "InvoiceNo": ["2", "1", "3", "4", "5"], "CustomerID": [10.0, 10.0, 10.0, None, 11.0],
        "InvoiceTimestamp": ["2011-01-02", "2011-01-01", "2011-03-01", "2011-01-01", "2011-01-05"],
        "FullyIdentified": [True, True, True, False, True]})
    items = pd.DataFrame({"InvoiceNo": ["1", "2", "2", "3", "4", "5"], "StockCode": ["A", "B", "C", "D", "E", "A"]})
    sequences = customer_sequences(baskets, items, "2011-01-01", "2011-02-01")
    assert sequences == {"10": [F("A"), F("BC")], "11": [F("A")]}
    assert top_products(sequences, 1) == ["A"]
    assert restrict(sequences, ["A"]) == {"10": [F("A")], "11": [F("A")]}


def test_arff_rows_follow_customers_and_mark_absent_items_missing(tmp_path):
    sequences = {"7": [F({"X"}), F({"X", "Y"})], "5": []}
    text = write_sequence_arff(sequences, ["X", "Y"], tmp_path / "s.arff", "s").read_text().splitlines()
    assert "@attribute customer {5,7}" in text
    assert "@attribute pX {X}" in text
    data = text[text.index("@data") + 1:]
    assert data == ["5,?,?", "7,X,?", "7,X,Y"]


def test_parse_gsp_output_format():
    from src.sequence_data import parse_gsp
    text = """Frequent Sequences Details (filtered):

- 1-sequences

[1] <{85123A}> (500)
[2] <{22423}> (300)

- 2-sequences

[1] <{85123A}{85123A}> (273)
[2] <{22423,85123A}> (90)
"""
    assert parse_gsp(text) == [((F({"85123A"}),), 500), ((F({"22423"}),), 300),
                               ((F({"85123A"}), F({"85123A"})), 273), ((F({"22423", "85123A"}),), 90)]


def test_rules_use_the_prefix_support():
    from src.sequence_data import sequential_rules
    patterns = [((F("A"),), 50), ((F("B"),), 40), ((F("A"), F("B")), 10), ((F("A"), F("A")), 20), ((F("AB"),), 30)]
    rules = sequential_rules(patterns, 100).set_index("pattern")
    assert list(rules.index) == ["<{A}{B}>", "<{A}{A}>"]   # one-element patterns give no rule
    assert rules.loc["<{A}{B}>", "confidence"] == 0.2
    assert rules.loc["<{A}{A}>", "repeat"] and not rules.loc["<{A}{B}>", "repeat"]


def test_forward_check_compares_with_all_active_customers():
    from src.sequence_data import forward_check
    history = {"1": [F("A")], "2": [F("A")], "3": [F("C")], "4": [F("A")]}
    future = {"1": [F("B")], "2": [F("C")], "3": [F("B")]}          # customer 4 is not active after the cutoff
    result = forward_check(history, future, (F("A"),), F("B"))
    assert result["active_customers"] == 3 and result["antecedent_customers"] == 2
    assert result["forward_rate"] == 0.5 and result["base_rate"] == 2 / 3
    assert result["forward_lift"] == 0.75


def test_forward_check_new_only_ignores_customers_who_already_bought_it():
    from src.sequence_data import forward_check
    history = {"1": [F("A")], "2": [F("AB")], "3": [F("C")], "4": [F("C")]}
    future = {"1": [F("B")], "2": [F("B")], "3": [F("C")], "4": [F("B")]}
    result = forward_check(history, future, (F("A"),), F("B"), new_only=True)
    assert result["active_customers"] == 3            # customer 2 had already bought B
    assert result["antecedent_customers"] == 1 and result["forward_rate"] == 1.0
    assert result["base_rate"] == 2 / 3
