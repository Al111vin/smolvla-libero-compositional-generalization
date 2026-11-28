"""Prespecified paired descriptive contrasts; never promotes a checkpoint.

The caller must independently verify that matching IDs represent the same
initial states and compatible evaluation protocols. Keys alone cannot prove
pairing, independence, or the provenance of either observation.
"""
from collections.abc import Mapping
import math


def compare(reference, candidate):
    """Compare two mappings of strict integer IDs 0..19 to boolean outcomes."""
    expected = set(range(20))
    for outcomes in (reference, candidate):
        if not isinstance(outcomes, Mapping):
            raise TypeError('outcomes must be mappings')
        if any(type(key) is not int for key in outcomes):
            raise ValueError('initial state IDs must be strict integers')
        if set(outcomes) != expected:
            raise ValueError('exactly 20 matched init IDs required')
        if any(type(value) is not bool for value in outcomes.values()):
            raise ValueError('outcomes must be boolean')

    gains = [i for i in range(20) if candidate[i] and not reference[i]]
    losses = [i for i in range(20) if reference[i] and not candidate[i]]
    discordant = len(gains) + len(losses)
    p = (min(1.0, 2 * sum(math.comb(discordant, k)
                          for k in range(min(len(gains), len(losses)) + 1))
             / 2**discordant) if discordant else 1.0)
    return dict(reference_successes=sum(reference.values()),
                candidate_successes=sum(candidate.values()),
                gains=gains, losses=losses, exact_mcnemar_two_sided_p=p,
                automatic_checkpoint_selection=False, progression_gate_replaced=False)
