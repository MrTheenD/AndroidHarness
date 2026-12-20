package com.androidharness.app.llm

/**
 * OpenCode Go is a separate catalog from pay-as-you-go Zen: its models are
 * only served under `/inference/go/...`. A saved connection that points a
 * Go-only free model at a Zen (or pay-as-you-go inference) base URL fails
 * with "Model is unavailable" even though the key and model are both fine,
 * so those three models are routed to the Go base for their wire. Every
 * other model keeps the base URL the user saved, untouched.
 */
object OpenCodeGo {
    /** Chat Completions / Responses / model-list base for Go. */
    const val BASE_URL = "https://opencode.ai/inference/go/openai/v1"

    /** Anthropic Messages base for Go; the provider appends `/v1/messages`. */
    const val ANTHROPIC_BASE_URL = "https://opencode.ai/inference/go/anthropic"

    /** Go's zero-cost models; they exist in no other OpenCode catalog. */
    val FREE_MODELS = setOf(
        "beam-contributor",
        "iceman-contributor-free",
        "subq-savant-1.4-free",
    )

    fun isFreeModel(model: String): Boolean = model.trim() in FREE_MODELS

    /**
     * The config to actually send [config]'s request with: identical unless
     * it names a Go free model on a non-Go OpenCode endpoint, in which case
     * only the base URL moves to the Go catalog for the same wire.
     */
    fun routedConfig(config: ProviderConfig): ProviderConfig {
        if (!isFreeModel(config.model)) return config
        val uri = runCatching { java.net.URI(config.baseUrl.trim()) }.getOrNull() ?: return config
        if (uri.host?.lowercase() != "opencode.ai") return config
        val path = uri.path.orEmpty().trimEnd('/')
        // Already on Go, or some other opencode.ai surface we do not own.
        if (path == "/inference/go" || path.startsWith("/inference/go/")) return config
        val knownWrongCatalog = path.isEmpty() || path == "/v1" || path.startsWith("/v1/") ||
            path == "/zen" || path.startsWith("/zen/") ||
            path == "/inference" || path.startsWith("/inference/")
        if (!knownWrongCatalog) return config
        val base = when (config.type) {
            ProviderType.OPENAI_COMPAT, ProviderType.OPENAI_RESPONSES -> BASE_URL
            ProviderType.ANTHROPIC -> ANTHROPIC_BASE_URL
            // Gemini's Go base has a different shape; leave that wire alone.
            ProviderType.GEMINI -> return config
        }
        return if (base == config.baseUrl.trimEnd('/')) config else config.copy(baseUrl = base)
    }

    /** Effective base URL for [config] after Go routing. */
    fun routedBaseUrl(config: ProviderConfig): String = routedConfig(config).baseUrl
}
