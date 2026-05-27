from __future__ import annotations


class GatewayError(Exception):
    http_status: int = 500
    code: str = "gateway_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class ValidationError(GatewayError):
    http_status = 400
    code = "validation_error"


class AuthError(GatewayError):
    http_status = 401
    code = "unauthorized"


class RateLimitedError(GatewayError):
    http_status = 429
    code = "rate_limited"


class CacheMiss(GatewayError):
    http_status = 404
    code = "cache_miss"


class NoCandidateError(GatewayError):
    http_status = 503
    code = "no_candidate"


class ProviderError(GatewayError):
    http_status = 502
    code = "provider_error"
    retriable_same_provider: bool = False

    def __init__(self, message: str, *, provider: str, model: str | None = None) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model


class ProviderTimeout(ProviderError):
    code = "provider_timeout"
    retriable_same_provider = True


class ProviderRateLimit(ProviderError):
    http_status = 429
    code = "provider_rate_limit"
    retriable_same_provider = False  # back off, but skip this provider for the current request

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model: str | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message, provider=provider, model=model)
        self.retry_after_s = retry_after_s


class ProviderUnavailable(ProviderError):
    http_status = 503
    code = "provider_unavailable"
    retriable_same_provider = False
