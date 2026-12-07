# Contributing to Seismo Analytic

Thank you for your interest. Bug reports, questions, suggestions and code are all welcome.

## Report a problem or ask a question

Open an issue at https://github.com/payam-asa/seismo-analytic/issues. Please include:

- what you did (the command, or the app tab and settings; the settings file saved from the app helps),
- what you expected and what happened (error message or a screenshot),
- your operating system, Python version and `seismoanalytic --version`,
- if you can, a small data file that shows the problem. Only share data you are allowed to share.

## Contribute code

1. Fork the repository and create a branch.
2. Install in development mode: `pip install -e ".[all]"`.
3. Make the change and add a test in `tests/` (synthetic data only; no third-party data files).
4. Run `python -m pytest -q` and check that all tests pass.
5. Add a line to `CHANGELOG.md` and open a pull request describing the change.

Methods should be implemented from the published papers and cited in the README and the app's About tab.
Do not copy code from software under an incompatible licence.

## Conduct

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
