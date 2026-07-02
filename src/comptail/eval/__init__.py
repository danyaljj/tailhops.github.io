"""Model evaluation: the *dependent* variable.

Produces 2-hop accuracy and the single-hop controls acc_A / acc_B. Deliberately
separated from `freq` so the rareness axis and the failure outcome never share
an instrument (the core anti-circularity rule).
"""
