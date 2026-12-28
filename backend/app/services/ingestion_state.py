from threading import Lock

_lock = Lock()

_state = {
    "status": "initializing",
    "indexed_chunks": 0,
    "error": None,
}


def update_ingestion_state(
    status=None,
    indexed_chunks=None,
    error=None
):
    with _lock:
        if status is not None:
            _state["status"] = status

        if indexed_chunks is not None:
            _state["indexed_chunks"] = indexed_chunks

        _state["error"] = error


def get_ingestion_state():
    with _lock:
        return dict(_state)
