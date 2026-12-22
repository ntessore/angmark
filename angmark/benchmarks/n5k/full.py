"""Full width of the redshift bins."""

from .. import n5k


def problem():
    return n5k.problem("n5k-full", "full")


def target():
    return n5k.target(n5k.original("full"), "full")
