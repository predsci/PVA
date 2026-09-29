"""Fixture module: raises on import.

Used by ``test_run.py`` to exercise
:func:`_pva.run.import_in_background`'s re-raise-on-the-caller's-thread
behavior -- never imported for any other reason.
"""

raise RuntimeError("deliberate import-time failure for import_in_background tests")
