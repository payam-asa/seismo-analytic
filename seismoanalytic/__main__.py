"""`python -m seismoanalytic ...` = the `seismoanalytic` command."""
import sys

from .cli import main

sys.exit(main())
