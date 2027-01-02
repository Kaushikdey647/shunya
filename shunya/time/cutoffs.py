"""When Alpaca's SIP bars become readable, and where ``close``-mode bars stop."""

from __future__ import annotations

from datetime import timedelta

# The free plan rejects SIP requests for the last 15 minutes; daily bars use a minute of slack.
SIP_DELAY = timedelta(minutes=16)
# ``close``-mode bars stop this long before the close. They are readable 15 minutes later, before Alpaca's
# market-on-close cutoff (10 minutes before the close).
PRECLOSE_LEAD = timedelta(minutes=30)
PRECLOSE_DELAY = timedelta(minutes=15, seconds=5)
