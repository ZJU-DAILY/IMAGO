"""The console's baseline methods, run from pinned upstream submodules with MIRA-MEM's models.

omni, mma, m2a, visualmem each expose a Memory adapter. web_memory owns console
repositories; web_jobs owns jobs, sessions, answering and background updates.
Omni runs in .venv; the other adapters run in .venvs/<method>. omni_store handles
Omni's native files without importing models. model_server/services provide the
shared model gateway and VisualMem's local MemOS dependencies.
"""
