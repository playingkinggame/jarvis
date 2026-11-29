"""Publishing pipeline.

``ingest``       normalize a folder or upload into an isolated workspace
``zip_handler``  zip-slip-safe archive extraction
``scanner``      structural scan and framework detection
``sensitive``    sensitive-file and secret-content blocking
``metadata_generator`` names, topics, gitignore and license text
``readme_generator``    LLM-assisted README with an offline fallback
``commit_planner``      several logical commits instead of one dump
``duplicate_check``     warn about similar repositories before creating
``gitops``       fixed-argument git operations, token never in the remote
``publisher``    approved new/update publishing, no force push
``auto_mode``    source-only preview generation
``manual_mode``  user-controlled preview plus per-field suggestions
"""
