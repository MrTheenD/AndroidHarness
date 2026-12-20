package com.androidharness.app.llm

import com.androidharness.app.agent.CustomReasoning
import com.androidharness.app.llm.jsonArrayOrAbsent
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.longOrNull
import okhttp3.OkHttpClient
import okhttp3.Request
import java.util.concurrent.TimeUnit

/**
 * One entry of a provider's model catalog. [reasoning] is a tri-state:
 * true/false when the endpoint reports capability (e.g. OpenRouter's
 * `supported_parameters`), null when unknown, the UI then falls back to
 * [reasoningCapable] id heuristics.
 */
@Serializable
data class ModelEntry(
    val id: String,
    val reasoning: Boolean? = null,
    val contextTokens: Long? = null,
    val custom: Boolean = false,
    val note: String? = null,
    val displayName: String? = null,
    val reasoningEfforts: List<String>? = null,
    val defaultReasoningEffort: String? = null,
    /** Distinguishes Gemini's reported thinking field from older cached family-name guesses. */
    val reasoningReported: Boolean = false,
    /** Explicit catalog metadata only. Null means this connection did not report it. */
    val tools: Boolean? = null,
    val imageInput: Boolean? = null,
)

/** Family-based thinking-capability hint for endpoints that don't report it. */
fun reasoningCapable(modelId: String): Boolean {
    val m = modelId.lowercase()
    return Regex(
        "(^|/)(o[1345]([-.]|$)|gpt-5)" +                 // OpenAI reasoning families
            "|deepseek-(r1|reasoner)|deepseek-v[4-9]" +   // DeepSeek reasoners / v4+
            "|claude" +                                   // Claude 3.7+ all support thinking
            "|gemini-[23]\\.[0-9]" +                      // Gemini 2.x/3.x flash/pro
            "|qwen3|glm-[45]|minimax-m2|nemotron|hy3|kimi-latest|k2",
    ).containsMatchIn(m)
}

/**
 * Family-based vision-capability heuristic.
 * Returns false for models known to reject multimodal/image input payloads.
 */
fun visionCapable(modelId: String): Boolean {
    val m = modelId.lowercase()
    if (m.contains("-vl") || m.contains("vision") || m.contains("omni") || m.contains("4o") ||
        m.contains("gemini") || m.contains("claude") || m.contains("gpt-4-turbo") ||
        // V4 Pro is text-only; only the Flash variants support image input.
        m.contains("deepseek-v4-flash") || m.contains("deepseek-v4.1-flash")
    ) {
        return true
    }
    return !Regex(
        "(^|/)(deepseek-(chat|coder|r1|reasoner|v[0-9])|qwen.*coder|o1-mini|codellama|mistral-(tiny|small|embed)|llama-.*-(?!.*vision))",
    ).containsMatchIn(m)
}

/** Fetches the model catalog from a provider, also doubles as a connection test. */
object ModelCatalog {

    @Volatile var chatGptModels: (suspend (String) -> List<ModelEntry>)? = null

    private val json = Json { ignoreUnknownKeys = true }
    private val client = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(20, TimeUnit.SECONDS)
        .build()

    sealed interface Result {
        data class Models(val models: List<ModelEntry>, val latencyMs: Long) : Result
        data class Failed(val message: String, val status: Int? = null) : Result
    }

    suspend fun listModels(config: ProviderConfig, apiKey: String, httpClient: OkHttpClient = client): Result =
        withContext(Dispatchers.IO) {
            if (com.androidharness.app.chatgpt.ChatGptProtocol.isProvider(config.id)) {
                return@withContext try {
                    Result.Models(checkNotNull(chatGptModels) { "Connect ChatGPT in Settings > Connected accounts." }(config.id), 0)
                } catch (e: kotlinx.coroutines.CancellationException) { throw e
                } catch (e: Exception) { Result.Failed(e.message ?: "Could not refresh ChatGPT models.") }
            }
            if (com.androidharness.app.local.LocalModelCatalog.isLocal(config.id)) {
                return@withContext Result.Models(listOf(ModelEntry(config.model, note = "On-device · tools and vision depend on model and projector")), 0)
            }
            val started = System.currentTimeMillis()
            try {
                val request = buildRequest(config, apiKey)
                ProviderHeaders.client(config, httpClient).newCall(request).execute().use { resp ->
                    if (!resp.isSuccessful) {
                        // Keep the provider's own reason (entitlement, privacy
                        // block, retired model), not just the status line.
                        val reason = ProviderErrorText.reason(resp.body?.string().orEmpty())
                        return@use Result.Failed(
                            "HTTP ${resp.code}: ${reason ?: resp.message}", resp.code)
                    }
                    val body = resp.body?.string() ?: return@use Result.Failed("Empty response")
                    val entries = if (config.id == HarnessProvider.ID) HarnessProvider.parseKiloCatalog(body)
                        else parseCatalog(config.type, body, OpenCodeGo.routedBaseUrl(config))
                    Result.Models(entries, System.currentTimeMillis() - started)
                }
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                Result.Failed(ProviderTls.failureMessage(e, "Connection failed"))
            }
        }

    internal fun buildRequest(config: ProviderConfig, apiKey: String): Request {
        if (config.id == HarnessProvider.ID) return Request.Builder()
            .url(HarnessProvider.KILO_BASE_URL + "/models")
            .header("User-Agent", HarnessProvider.USER_AGENT).build()
        val authed = apiKey.isNotBlank() && apiKey != OpenAiCompatProvider.LOCAL_KEY
        val baseUrl = OpenCodeGo.routedBaseUrl(config)
        val (url, requestBuilder) = when (config.type) {
            // Responses is OpenAI-only; its model listing is identical.
            ProviderType.OPENAI_COMPAT, ProviderType.OPENAI_RESPONSES ->
                baseUrl.trimEnd('/') + "/models" to
                    Request.Builder().apply { if (authed) header("Authorization", "Bearer $apiKey") }

            ProviderType.ANTHROPIC -> baseUrl.trimEnd('/') + "/v1/models" to
                Request.Builder()
                    .apply { if (authed) header("x-api-key", apiKey) }
                    .header("anthropic-version", "2023-06-01")

            ProviderType.GEMINI ->
                baseUrl.trimEnd('/') + "/models" to
                    Request.Builder().apply { if (authed) header("x-goog-api-key", apiKey) }
        }
        val rawRequest = requestBuilder.url(url).build()
        val request = when {
            config.id == HarnessProvider.ID -> HarnessProvider.anonymous(rawRequest)
            HarnessProvider.isOpenCode(config) -> HarnessProvider.withSession(rawRequest.newBuilder(), null).build()
            else -> rawRequest
        }
        return ProviderHeaders.apply(request.newBuilder(), config).build()
    }

    /**
     * Pure parser, unit-testable without HTTP. [baseUrl] only decides how a
     * zero-cost entry is labelled: on OpenCode's pay-as-you-go catalog those
     * are free-tier models that only answer inside OpenCode itself, while
     * Go's zero-cost models and other providers' really are free here.
     */
    internal fun parseCatalog(
        type: ProviderType,
        body: String,
        baseUrl: String? = null,
    ): List<ModelEntry> {
        val root = runCatching { json.parseToJsonElement(body).jsonObject }.getOrNull()
            ?: return emptyList()
        return when (type) {
            ProviderType.OPENAI_COMPAT, ProviderType.OPENAI_RESPONSES, ProviderType.ANTHROPIC ->
                root["data"]?.jsonArrayOrAbsent()?.mapNotNull { el ->
                    val obj = el as? JsonObject ?: return@mapNotNull null
                    val id = (obj["id"] as? JsonPrimitive)?.takeIf { it.isString }
                        ?.contentOrNull?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                    // Catalogs that mix model kinds (OpenCode Go lists chat,
                    // embedding and decision models together) tag each entry;
                    // only chat models belong in the picker.
                    val kind = (obj["type"] as? JsonPrimitive)?.takeIf { it.isString }
                        ?.contentOrNull?.trim()?.lowercase(java.util.Locale.ROOT)
                    if (kind in setOf("embedding", "embeddings", "decision", "systemone")) {
                        return@mapNotNull null
                    }
                    val capabilities = obj["capabilities"]?.jsonObjectOrAbsent()
                    val capabilityReasoning = capabilities?.get("reasoning")?.jsonObjectOrAbsent()
                    val effort = obj["effort"] as? JsonObject
                    val reasoningObj = obj["reasoning"] as? JsonObject
                    val efforts = reportedEfforts(effort?.get("supported_levels")
                        ?: reasoningObj?.get("supported_efforts")
                        ?: capabilityReasoning?.get("effort")
                        ?: obj["supported_reasoning_efforts"] ?: obj["supported_reasoning_levels"])
                    val capabilityDefault = capabilityReasoning?.get("default")?.jsonObjectOrAbsent()
                        ?.takeIf {
                            (it["type"] as? JsonPrimitive)?.contentOrNull == "effort"
                        }?.get("value")
                    val defaultEffort = ((effort?.get("default_level") ?: reasoningObj?.get("default_effort")
                        ?: capabilityReasoning?.get("default_effort") ?: capabilityDefault
                        ?: obj["default_reasoning_effort"] ?: obj["default_reasoning_level"]) as? JsonPrimitive)
                        ?.takeIf { it.isString }?.content?.trim()?.lowercase(java.util.Locale.ROOT)
                        ?.takeIf { it in efforts.orEmpty() }
                    // OpenRouter-style capability reporting; absent elsewhere.
                    // OpenCode reports capabilities.reasoning as an object
                    // with a supported flag instead of a bare boolean.
                    val capabilityReasoningSupported =
                        (capabilityReasoning?.get("supported") as? JsonPrimitive)?.booleanOrNull
                    val reasoning = (obj["reasoning"] as? JsonPrimitive)?.booleanOrNull
                        ?: (capabilities?.get("reasoning") as? JsonPrimitive)?.booleanOrNull
                        ?: capabilityReasoningSupported
                        ?: efforts?.any { it !in setOf("none", "disabled", "off") }
                        ?: obj["supported_parameters"]?.jsonArrayOrAbsent()?.let { params ->
                        params.any { p ->
                            (p as? JsonPrimitive)?.contentOrNull?.contains("reasoning") == true
                        }
                    }
                    // llm7 reports {"tokens":400000,"chars":null} rather than
                    // a scalar context_window; OpenCode reports limit.context.
                    // Unknown metadata must not block setup.
                    val window = obj["context_window"]
                    val ctx = sequenceOf(obj["context_length"], obj["max_tokens"], window,
                        window.jsonObjectOrAbsent()?.get("tokens"),
                        obj["limit"]?.jsonObjectOrAbsent()?.get("context"))
                        .mapNotNull { (it as? JsonPrimitive)?.longOrNull }
                        .firstOrNull { it > 0 }
                    val displayName = (obj["name"] as? JsonPrimitive)?.takeIf { it.isString }
                        ?.contentOrNull?.trim()?.takeIf { it.isNotEmpty() && it != id }
                    ModelEntry(id, reasoning, ctx,
                        note = if (zeroCost(obj)) freeNote(baseUrl) else null,
                        displayName = displayName,
                        reasoningEfforts = efforts, defaultReasoningEffort = defaultEffort,
                        reasoningReported = efforts != null || capabilityReasoningSupported != null,
                        tools = reportedTools(obj), imageInput = reportedImageInput(obj))
                } ?: emptyList()

            ProviderType.GEMINI ->
                root["models"]?.jsonArrayOrAbsent()?.mapNotNull { el ->
                    val obj = el as? JsonObject ?: return@mapNotNull null
                    val name = (obj["name"] as? JsonPrimitive)?.takeIf { it.isString }?.contentOrNull
                        ?.removePrefix("models/")?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                    val thinking = (obj["thinking"] as? JsonPrimitive)?.booleanOrNull
                    ModelEntry(name, reasoning = thinking, reasoningReported = thinking != null)
                } ?: emptyList()
        }.sortedBy { it.id }
    }

    private fun reportedEfforts(value: JsonElement?): List<String>? {
        val array = value as? JsonArray ?: return null
        if (array.size > 16) return null
        val names = array.map { item ->
            val name = ((if (item is JsonObject) item["effort"] else item) as? JsonPrimitive)
                ?.takeIf { it.isString }?.content?.trim() ?: return null
            if (name.isBlank() || name.length > 32 || name.any(Char::isISOControl)) return null
            name.lowercase(java.util.Locale.ROOT)
        }.distinct()
        // OpenRouter lists supported_efforts from highest to lowest. When every name is a
        // known level, order them lowest to highest; custom names keep the provider's order.
        val levels = names.map { CustomReasoning.native(it) ?: return names }
        return names.indices.sortedBy { levels[it].rank }.map(names::get)
    }

    internal fun reportedTools(obj: JsonObject): Boolean? {
        // OpenCode shape: capabilities.tools is {supported: bool} (or a bool).
        val capabilityTools = obj["capabilities"]?.jsonObjectOrAbsent()?.get("tools")
        (capabilityTools as? JsonPrimitive)?.booleanOrNull?.let { return it }
        (capabilityTools?.jsonObjectOrAbsent()?.get("supported") as? JsonPrimitive)
            ?.booleanOrNull?.let { return it }
        val parameters = obj["supported_parameters"] as? JsonArray ?: return null
        if (parameters.any { (it as? JsonPrimitive)?.takeIf { p -> p.isString }?.content == "tools" }) return true
        return false.takeIf { parameters.all { it is JsonPrimitive && it.isString } }
    }

    internal fun reportedImageInput(obj: JsonObject): Boolean? =
        inputImages((obj["architecture"] as? JsonObject)?.get("input_modalities"))
            // OpenCode shape: modalities.input, with MIME-style entries.
            ?: inputImages(obj["modalities"]?.jsonObjectOrAbsent()?.get("input"))

    internal fun inputImages(value: JsonElement?): Boolean? {
        val modalities = value as? JsonArray ?: return null
        if (modalities.any {
                val name = (it as? JsonPrimitive)?.takeIf { p -> p.isString }?.content
                name == "image" || name?.startsWith("image/") == true
            }) return true
        return false.takeIf { modalities.all { it is JsonPrimitive && it.isString } }
    }

    /**
     * True only when the catalog explicitly prices both directions at zero
     * (OpenCode: cost.text.input.price / cost.text.output.price). A missing
     * or partial price is unknown, never "free".
     */
    internal fun zeroCost(obj: JsonObject): Boolean {
        val cost = obj["cost"]?.jsonObjectOrAbsent() ?: return false
        fun price(value: JsonElement?): Double? =
            (value as? JsonPrimitive)?.takeIf { !it.isString }?.contentOrNull?.toDoubleOrNull()
        val text = cost["text"]?.jsonObjectOrAbsent()
        val input = price(text?.get("input")?.jsonObjectOrAbsent()?.get("price"))
            ?: price(cost["input"])
        val output = price(text?.get("output")?.jsonObjectOrAbsent()?.get("price"))
            ?: price(cost["output"])
        return input == 0.0 && output == 0.0
    }

    /**
     * Zero-cost label for [baseUrl]. OpenCode's pay-as-you-go catalog mixes
     * paid models with free-tier ones that return 403 in other harnesses
     * even with a key, so calling those "Free" would send users into a
     * wall; Go's catalog (and every other provider) keeps the plain label.
     */
    internal fun freeNote(baseUrl: String?): String {
        val uri = runCatching { java.net.URI(baseUrl?.trim().orEmpty()) }.getOrNull()
        if (uri?.host?.lowercase() != "opencode.ai") return "Free"
        val path = uri.path.orEmpty().trimEnd('/')
        val go = path == "/inference/go" || path.startsWith("/inference/go/") ||
            path == "/zen/go" || path.startsWith("/zen/go/")
        return if (go) "Free" else "Free in OpenCode only"
    }
}
