"""HTTP routers mounted by :mod:`backend.main`.

Each module owns one API area (status, chat, publish, repos, profile, memory,
upload, actions, settings, webhook).  Every router is registered in
``backend.main.create_app``.
"""
