"""PVA package root.

``__version__`` is the single source of truth for the app version:
``deploy.sh`` reads it by default (``--version`` overrides, ``git
describe`` is only a last-resort fallback) and ``branding.app_version``
returns it for the splash screen / ``QApplication.setApplicationVersion``.
"""

__version__ = "1.10.0"
