class AppError(Exception):
    """An expected failure with a stable code and a message that is safe to return."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class RuntimeUnavailable(AppError):
    def __init__(self, message: str = "The local model runtime is unavailable. Try again shortly."):
        super().__init__(503, "model_runtime_unavailable", message)


class TenantIsolationError(RuntimeError):
    """An isolation invariant broke. Never handled or retried: the request fails closed."""
