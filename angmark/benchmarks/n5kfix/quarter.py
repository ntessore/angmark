"""Quarter width of the redshift bins."""

from .. import n5k, n5kfix


def problem():
    return n5k.problem("n5kfix-quarter", "quarter")


def target():
    return n5k.target(n5kfix.recomputed("quarter"), "quarter")
