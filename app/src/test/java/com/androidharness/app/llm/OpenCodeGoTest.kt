package com.androidharness.app.llm

import kotlinx.coroutines.runBlocking
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.junit.Assert.*
import org.junit.Test

class OpenCodeGoTest {
    private fun config(
        type: ProviderType = ProviderType.OPENAI_COMPAT,
        baseUrl: String = "https://opencode.ai/zen/v1",
        model: String = "beam-contributor",
    ) = ProviderConfig("custom", "OpenCode Go", type, baseUrl, model)

    @Test fun goFreeModelsOnZenRouteToGoCatalog() {
        for (model in OpenCodeGo.FREE_MODELS) {
            for (base in listOf(
                "https://opencode.ai/zen/v1",
                "https://opencode.ai/zen/go/v1",
                "https://opencode.ai/zen",
                "https://opencode.ai/inference/openai/v1",
                "https://opencode.ai/v1",
            )) {
                assertEquals(
                    "$model on $base",
                    OpenCodeGo.BASE_URL,
                    OpenCodeGo.routedBaseUrl(config(baseUrl = base, model = model)),
                )
            }
        }
    }

    @Test fun anthropicWireRoutesToGoAnthropicBase() {
        assertEquals(
            OpenCodeGo.ANTHROPIC_BASE_URL,
            OpenCodeGo.routedBaseUrl(
                config(ProviderType.ANTHROPIC, "https://opencode.ai/zen", "iceman-contributor-free"),
            ),
        )
    }

    @Test fun payAsYouGoAndOtherProvidersAreUntouched() {
        // A Zen/pay-as-you-go model keeps the endpoint the user saved.
        assertEquals(
            "https://opencode.ai/zen/v1",
            OpenCodeGo.routedBaseUrl(config(model = "big-pickle")),
        )
        assertEquals(
            "https://opencode.ai/inference/openai/v1",
            OpenCodeGo.routedBaseUrl(
                config(baseUrl = "https://opencode.ai/inference/openai/v1", model = "kimi-k3"),
            ),
        )
        // Already on Go: no rewrite.
        assertEquals(
            OpenCodeGo.BASE_URL,
            OpenCodeGo.routedBaseUrl(config(baseUrl = OpenCodeGo.BASE_URL)),
        )
        // A same-named model on someone else's gateway is not ours to move.
        assertEquals(
            "https://proxy.example.com/v1",
            OpenCodeGo.routedBaseUrl(config(baseUrl = "https://proxy.example.com/v1")),
        )
        // Gemini wire is left alone.
        assertEquals(
            "https://opencode.ai/zen/v1",
            OpenCodeGo.routedBaseUrl(config(ProviderType.GEMINI)),
        )
    }

    @Test fun chatCatalogAndKeyCheckAllUseTheGoBase() {
        val broken = config()
        val body = "{}".toRequestBody("application/json".toMediaType())
        val chat = OpenAiCompatProvider(okhttp3.OkHttpClient(), ProviderFactory.json)
            .buildRequest(broken, "fixture-key", body, RequestOptions(cacheKey = "sess-1"))
        assertEquals("${OpenCodeGo.BASE_URL}/chat/completions", chat.url.toString())
        assertEquals("Bearer fixture-key", chat.header("Authorization"))
        assertEquals("sess-1", chat.header(HarnessProvider.SESSION_HEADER))
        assertTrue(chat.header("User-Agent").orEmpty().startsWith("AndroidHarness/"))

        val responses = OpenAiResponsesProvider(okhttp3.OkHttpClient(), ProviderFactory.json)
            .buildRequest(
                config(ProviderType.OPENAI_RESPONSES, model = "subq-savant-1.4-free"),
                "fixture-key", body, RequestOptions(cacheKey = "sess-2"),
            )
        assertEquals("${OpenCodeGo.BASE_URL}/responses", responses.url.toString())
        assertEquals("sess-2", responses.header(HarnessProvider.SESSION_HEADER))

        val catalog = ModelCatalog.buildRequest(broken, "fixture-key")
        assertEquals("${OpenCodeGo.BASE_URL}/models", catalog.url.toString())
        assertEquals("Bearer fixture-key", catalog.header("Authorization"))

        val keyCheck = ProviderKeyCheck.buildRequest(broken, "fixture-key")
        assertEquals("${OpenCodeGo.BASE_URL}/chat/completions", keyCheck.url.toString())
        assertFalse(keyCheck.header(HarnessProvider.SESSION_HEADER).isNullOrBlank())
    }

    @Test fun probeWireKnowsGoFreeModelWiresWithoutProbingZen() = runBlocking {
        assertEquals(ProviderType.OPENAI_COMPAT, HarnessProvider.probeWire("beam-contributor"))
        assertEquals(ProviderType.OPENAI_COMPAT, HarnessProvider.probeWire("iceman-contributor-free"))
        assertEquals(
            ProviderType.OPENAI_RESPONSES,
            HarnessProvider.probeWire("subq-savant-1.4-free"),
        )
    }

    @Test fun goEntitlementErrorReachesChatAndKeyCheckIntact() {
        val body = """{"type":"error","error":{"type":"EntitlementError",""" +
            """"message":"OpenCode Go subscription required."}}"""
        assertTrue(ApiException(403, body).message.orEmpty()
            .contains("OpenCode Go subscription required."))
        assertEquals(
            "HTTP 403 Forbidden: OpenCode Go subscription required.",
            ProviderKeyCheck.errorMessage(403, "Forbidden", body, "beam-contributor"),
        )
    }
}
