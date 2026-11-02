"""PVA package root.

``__version__`` is the single source of truth for the app version:
``deploy.sh`` reads it by default (``--version`` overrides, ``git
describe`` is only a last-resort fallback) and ``branding.app_version``
returns it for the splash screen / ``QApplication.setApplicationVersion``.
"""

__version__ = "1.11.0"
__copyright__ = "© 2026 Predictive Science Inc."
__license__ = "Apache-2.0"
