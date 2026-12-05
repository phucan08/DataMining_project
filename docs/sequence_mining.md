# Sequence mining: what customers buy on later invoices

This is the "sequence mining method" of the course brief. Association rules (the existing work) find products bought **on the same invoice**. Sequential patterns add **time order**: a customer bought A on one invoice and B on a later one.

The analysis uses train data for mining. Purchases after the cutoff are used only to check the patterns. Nothing in the frozen evaluation is touched.

**Script:** `scripts/run_sequence_mining.py` (about 15 s) · **Logic:** `src/sequence_data.py` · **Weka runner:** `src/WekaSequenceMiner.java` · **Tests:** `tests/test_sequence_data.py`

```bash
.venv/bin/python scripts/run_sequence_mining.py
.venv/bin/python scripts/run_sequence_mining.py --report-only   # reuse the saved Weka output
```

**Requires Weka's `generalizedSequentialPatterns` package.** GSP is not in `weka.jar` since Weka 3.8. Install it with:

```bash
java -cp weka.jar weka.core.WekaPackageManager -install-package generalizedSequentialPatterns
```

The jar is looked up in `~/wekafiles/packages/` (override with `GSP_JAR`). It must be included in the submission's `code/` folder.

**Outputs:**
- `data/sequences/customer_sequences_train.arff` (input).
- `results/sequences/gsp_output.txt` (Weka's output) and `GSP.model`.
- `results/tables/sequences/{gsp_patterns,sequential_rules}.csv` and `summary.json`.
- `results/figures/32_sequential_rules.svg`.

## Data and method

- **Sequences:** one per identified customer with train purchases (3,145 customers). Each element of a sequence is one invoice's set of products, in time order.
- **Items:** the 100 products bought by the most train customers.
  - Weka's GSP tests every candidate against every invoice row, attribute by attribute, so the full 3,564-product vocabulary is not practical.
  - Invoices with none of these products drop out, but the customer stays in the support denominator.
- **Algorithm:** Weka GeneralizedSequentialPatterns (Srikant & Agrawal, 1996) with minimum support 2% of customers (63). It took 6.8 s.
- **ARFF layout:** attribute 0 is the customer. Each product is an attribute whose single value is its code, or missing when the product is not on that invoice.
  - The package's input check refuses missing values, although its matching code handles them exactly as intended: a missing value means "not on this invoice".
  - `WekaSequenceMiner` relaxes only that check through a subclass. The algorithm is unchanged.
  - Writing "not bought" as a value instead would turn it into an item.
- **Verification:**
  - All 1,326 support counts Weka reports equal an independent Python count.
  - A brute-force search finds the same 953 frequent patterns of up to two items, with none missing and none extra.
- **Rules:** every pattern with two or more elements gives a rule "prefix, then later the last element". For example, ⟨{A}{B}⟩ gives "bought A, later bought B", with confidence = support(⟨{A}{B}⟩) / support(⟨{A}⟩).
- **Check on later purchases** (2011-08-01 to 2011-12-09, customers with at least one invoice then):
  - *Repeat rules* ⟨{A}{A}⟩: share of customers who bought A before the cutoff that buy A again afterwards, against the share of all active customers who buy A.
  - *Cross-product rules* ⟨{A}{B}⟩: the cross-selling question. Among customers who had **never** bought B, does having bought A predict a first purchase of B? Compared with all such customers. Only rules with at least 20 matching customers are counted.
  - A stricter comparison is also reported: customers who had already bought B before.

## Results

**Patterns:** 1,326 frequent sequences.

| | Count |
|---|---:|
| Single products | 100 |
| Products on the same invoice (no order; the association-rule kind) | 424 |
| Two invoices in order, e.g. ⟨{A}{B}⟩ | 783 |
| Three or four invoices in order | 19 |

This gives 802 sequential rules: 73 repeat rules and 729 cross-product rules.

**1. Repeat buying is the strongest sequential pattern.**
- The most supported two-invoice patterns are the same product bought again:
  - ⟨{85123A}{85123A}⟩: 273 customers, 42% of 85123A buyers bought it again within train.
  - ⟨{22423}{22423}⟩: 219 customers.
  - ⟨{47566}{47566}⟩: 190 customers.
- After the cutoff, customers who had bought the product buy it again at a median rate of **47%**, against 8% for all active customers (median 5.6 times; at least 2.8 times for every one of the 73 repeat rules).
- Buying more often predicts more strongly. Customers who bought 85123A on three train invoices bought it again after the cutoff at 77%, against 55% for those who bought it on at least one.

**2. Cross-product sequences predict first purchases.**
- 664 cross-product rules have at least 20 matching customers who had never bought the target product.
- For 640 of them (96%), those customers buy the target product for the first time after the cutoff more often than other customers who had never bought it.
- The median is 3.3 times as often: 12.6% against 4.6% (quartiles 1.8× and 4.4×).
- Examples:
  - ⟨{85099B}{23203}⟩: 30% against 8%.
  - ⟨{20725}{23209}⟩: 25% against 7%.
- Many of the strongest targets (23202, 23203, 23209, 23245) were first sold in May–June 2011. So the patterns capture which existing customers go on to adopt newly launched products. Product names need the train catalog, which is not in the repository yet.

**3. For predicting B, the customer's own history with B matters more than the sequence.**
- Customers who had already bought B buy it again more often than customers who had bought A. This holds for 85% of cross-product rules; the median ratio is 0.65.
- Sequential cross-product rules are therefore useful for **first purchases** (cross-selling). Repeat buying and replenishment are better predicted from the customer's own past purchases of the same product.

**What this adds to the project:**
- The association rules say what to put in the same basket.
- The sequential rules say what a customer is likely to buy **next time**, which is a different use: reminders and follow-up offers.
- The result matches the classifier's finding that recency and frequency, i.e. the customer's own buying history, carry most of the signal about future purchases.

**Limitations:**
- Only the 100 most widely bought products were used, and the minimum support was 2%. Rarer sequences are not covered.
- The check uses one later period. It is a test of association over time, not of causation.
- "Active" customers are those with at least one later invoice, so the rates do not include customers who never came back.
