"""Allow ``python -m nfmirt`` to invoke the project command line."""

from .cli import main


raise SystemExit(main())
