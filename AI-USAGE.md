# How AI was used in this repository

This project was built in a pair-programming session with an AI assistant (Claude, Anthropic), working from the repository owner's goals; the commit history declares it with `Co-Authored-By` trailers.

**What the AI did:** proposed the design, wrote the statistics, the harness, the dataset generator, the tests and the documentation, ran the bake-off and interpreted the results (including the ranking flip).

**What the owner did:** chose the project and scope (a reusable evaluation harness with an honest bake-off), the constraints (zero cost, public repository) and reviewed the results.

**How correctness is checked, independently of who wrote the code:** the statistics are tested against known values and a coverage simulation; the dataset is regenerated and compared in CI; the baselines are committed and gated; and the README states what was *not* measured (the LLM arm). If you are evaluating this repository, read `tests/test_evalkit.py` and `docs/DECISIONS.md`, and ask the owner to explain a confidence interval and a paired test live.
