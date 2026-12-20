# Held-out next-day XGBoost examples

These de-identified examples contain only the model form inputs, in app order. Each sequence comes from a stay in the held-out test split; the stated class is the actual held-out label for the day after the final input row. Duplicate same-day raw records were collapsed to medians. Blank cells are intentionally left empty.

- InvasiveVent_test_example.csv: Invasive ventilation next-day target on ICU day 14; 10 consecutive input days (days 4-13).
- NonInvasiveVent_test_example.csv: Noninvasive ventilation next-day target on ICU day 12; 8 consecutive input days (days 4-11).
- Oxygen_test_example.csv: Supplemental oxygen next-day target on ICU day 14; 10 consecutive input days (days 4-13).
- NoRespiratorySupport_test_example.csv: No respiratory support recorded next-day target on ICU day 14; 10 consecutive input days (days 4-13).
