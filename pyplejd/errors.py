class AuthenticationError(Exception):
    """Authentication failed."""


class ConnectionError(Exception):
    """Connection failed."""


class PlejdWriteError(Exception):
    """Writing a command to the Plejd mesh failed.

    Raised after a single quick reconnect-and-retry has also failed, so that
    callers (e.g. light turn_on/turn_off) can surface the failure instead of
    silently dropping the command.
    """
