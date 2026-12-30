"""Auto-apply the tier marker (``unit``/``integration``) by directory, so tests can
be selected with ``-m unit`` / ``-m integration`` without decorating each one."""

# Generated run artifacts can otherwise be collected by installed pytest plugins.
collect_ignore_glob = ["**/*.txt", "**/*.log", "**/*.out"]


def pytest_collection_modifyitems(items):
    for item in items:
        for tier in ("unit", "integration"):
            if tier in item.path.parts:
                item.add_marker(tier)
