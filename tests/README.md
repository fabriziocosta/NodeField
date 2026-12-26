# Test suite

Run `python -m pytest -q` from the repository root. Tests cover the maintained
NodeField graph study, node-set/context objectives, generic decoder, feasibility
and deduplication, learning from experimentation, oracle optimization, current
checkpoint format, domain corpora and notebook/API contracts.

`python -m nodefield.smoke` verifies training and generation without
external datasets. Historical regression tests for retired algorithms are
preserved in the [pre-clean-break research tag](https://github.com/fabriziocosta/NodeField/tree/pre-clean-break-20261226/tests).
