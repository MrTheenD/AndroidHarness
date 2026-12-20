package com.androidharness.app.llm

import com.androidharness.app.agent.CustomReasoning
import com.androidharness.app.agent.ThinkingLevel
import com.androidharness.app.agent.ThinkingSpecs
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.*
import org.junit.Test

class ModelCatalogTest {
    @Test fun providerReportedEffortsReachNativeRequestsAndCustomDefaults() = runBlocking {
        val config = ProviderConfig("detected", "DeepSeek", ProviderType.OPENAI_COMPAT, "https://api.deepseek.com/v1", "new-model")
        val response = """{"data":[{"id":"new-model","effort":{"supported_levels":["low","high","max"],"default_level":"high"}}]}"""
        val client = OkHttpClient.Builder().addInterceptor { chain ->
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                .body(response.toResponseBody("application/json".toMediaType())).build()
        }.build()
        val entry = (ModelCatalog.listModels(config, "fixture", client) as ModelCatalog.Result.Models).models.single()
        assertEquals(listOf("low", "high", "max"), entry.reasoningEfforts)
        assertEquals("high", entry.defaultReasoningEffort)
        assertEquals(true, entry.reasoning)
        val options = RequestOptions(thinking = ThinkingLevel.MAX,
            modelCatalogs = mapOf(config.id to listOf(entry)))
        val resolved = options.resolveThinking(config)
        assertEquals("Max", resolved.label)
        assertEquals("max", resolved.effort)
        assertEquals(listOf("Low", "High", "Max"), CustomReasoning.defaultLevels(resolved.spec))
        val body = OpenAiCompatProvider(client, ProviderFactory.json).buildRequestBody(config, "fixture", emptyList(), emptyList(), options)
        assertEquals("max", body["reasoning_effort"]!!.jsonPrimitive.content)
        assertEquals("enabled", body["thinking"]!!.jsonObject["type"]!!.jsonPrimitive.content)
        val restored = ProviderFactory.json.decodeFromString(ModelEntry.serializer(), ProviderFactory.json.encodeToString(ModelEntry.serializer(), entry))
        assertEquals(entry, restored)
    }

    @Test fun openRouterReasoningObjectEffortsNormalizeAndEnableLocalLanProvider() {
        val body = """{"data":[{
            "id":"gemini-4-neon",
            "context_length":1048576,
            "supported_parameters":["tools","reasoning","reasoning_effort"],
            "architecture":{"input_modalities":["text","image"]},
            "reasoning":{"mandatory":true,"default_enabled":true,"default_effort":"high","supported_efforts":["xhigh","high","medium","low"]}
        }]}"""
        val entry = ModelCatalog.parseCatalog(ProviderType.OPENAI_COMPAT, body).single()
        assertEquals(listOf("low", "medium", "high", "xhigh"), entry.reasoningEfforts)
        assertEquals("high", entry.defaultReasoningEffort)
        assertEquals(true, entry.reasoning)
        assertEquals(true, entry.reasoningReported)
        assertEquals(true, entry.tools)
        assertEquals(true, entry.imageInput)
        assertEquals(1048576L, entry.contextTokens)
        val lanConfig = ProviderConfig("lan", "Local Gateway", ProviderType.OPENAI_COMPAT, "http://192.168.1.50:8080/v1", "gemini-4-neon")
        val spec = ThinkingSpecs.forProvider(lanConfig, entry)
        assertEquals(ThinkingSpecs.Style.EFFORT, spec.style)
        assertEquals(listOf(
            ThinkingLevel.LOW,
            ThinkingLevel.MEDIUM,
            ThinkingLevel.HIGH,
            ThinkingLevel.XHIGH,
        ), spec.levels)
        assertEquals(ThinkingLevel.HIGH, spec.defaultLevel)
        assertEquals(listOf("Low", "Medium", "High", "X-High"), spec.reportedLevels)
    }

    @Test fun knownEffortsAreOrderedLowToHighButCustomNamesKeepTheirOrder() {
        val models = ModelCatalog.parseCatalog(ProviderType.OPENAI_COMPAT, """{"data":[
            {"id":"jumbled","reasoning":{"supported_efforts":["high","none","max","low","medium"]}},
            {"id":"custom","reasoning":{"supported_efforts":["turbo","high","low"]}}
        ]}""").associateBy { it.id }
        assertEquals(listOf("none", "low", "medium", "high", "max"), models.getValue("jumbled").reasoningEfforts)
        assertEquals(listOf("turbo", "high", "low"), models.getValue("custom").reasoningEfforts)
    }

    @Test fun malformedEffortListsStayUnknownAndUnavailableDefaultsAreDiscarded() {
        val models = ModelCatalog.parseCatalog(ProviderType.OPENAI_COMPAT, """{"data":[
            {"id":"malformed","effort":{"supported_levels":["high",null]}},
            {"id":"empty","effort":{"supported_levels":[]}},
            {"id":"case","supported_reasoning_levels":[{"effort":"LOW"},"High","high"],"default_reasoning_effort":"max"}
        ]}""").associateBy { it.id }
        assertNull(models.getValue("malformed").reasoningEfforts)
        assertNull(models.getValue("malformed").reasoning)
        assertEquals(emptyList<String>(), models.getValue("empty").reasoningEfforts)
        assertEquals(listOf("low", "high"), models.getValue("case").reasoningEfforts)
        assertNull(models.getValue("case").defaultReasoningEffort)
    }
    // Relevant fields captured from llm7.io /v1/models for issue #19.
    private val llm7Catalog = """{"object":"list","data":[
        {"id":"DeepSeek-V4-Flash-0731","reasoning":true,
         "context_window":{"tokens":400000,"chars":null},"capabilities":{"reasoning":true}},
        {"id":"codestral-latest","reasoning":false,
         "context_window":{"tokens":32000,"chars":null},"capabilities":{"reasoning":false}},
        {"id":"anthropic/claude-opus-4-6","reasoning":true,
         "context_window":{"tokens":null,"chars":null}}
    ]}"""

    @Test fun llm7SetupLoadsModelsWithStructuredContextWindows() = runBlocking {
        val config = ProviderConfig("", "", ProviderType.OPENAI_COMPAT, "https://api.llm7.io/v1", "")
        val client = OkHttpClient.Builder().addInterceptor { chain ->
            val request = chain.request()
            assertEquals("https://api.llm7.io/v1/models", request.url.toString())
            assertEquals("Bearer test-key", request.header("Authorization"))
            Response.Builder().request(request).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                .body(llm7Catalog.toResponseBody("application/json".toMediaType())).build()
        }.build()
        val result = ModelCatalog.listModels(config, "test-key", client)
        assertTrue("Setup failed: $result", result is ModelCatalog.Result.Models)
        val models = (result as ModelCatalog.Result.Models).models.associateBy { it.id }
        assertEquals(3, models.size)
        assertEquals(400000L, models.getValue("DeepSeek-V4-Flash-0731").contextTokens)
        assertEquals(true, models.getValue("DeepSeek-V4-Flash-0731").reasoning)
        assertEquals(32000L, models.getValue("codestral-latest").contextTokens)
        assertEquals(false, models.getValue("codestral-latest").reasoning)
        assertNull(models.getValue("anthropic/claude-opus-4-6").contextTokens)
    }

    @Test fun scalarWindowsAndOpenRouterCapabilitiesStillParseAcrossProtocols() {
        val body = """{"data":[
            {"id":"z","context_length":128000,"supported_parameters":["tools","reasoning"]},
            {"id":"a","max_tokens":"64000","supported_parameters":["tools"]},
            {"id":"m","context_window":32000,"reasoning":false}
        ]}"""
        for (type in listOf(ProviderType.OPENAI_COMPAT, ProviderType.OPENAI_RESPONSES, ProviderType.ANTHROPIC)) {
            assertEquals(listOf(ModelEntry("a", false, 64000, tools = true), ModelEntry("m", false, 32000),
                ModelEntry("z", true, 128000, tools = true)), ModelCatalog.parseCatalog(type, body))
        }
    }

    @Test fun structuredOptionalMetadataCannotDiscardValidModels() {
        val body = """{"data":[null,[],{"id":{}},{"id":false},{"id":""},
            {"id":"unknown","context_window":{"tokens":null,"chars":100000},"reasoning":{}},
            {"id":"fallback","context_length":{},"max_tokens":null,"context_window":{"tokens":"32000"},
             "reasoning":{},"capabilities":{"reasoning":false}},
            {"id":"mixed","supported_parameters":[null,{},[],"reasoning"],"context_window":[]}
        ]}"""
        assertEquals(listOf(ModelEntry("fallback", false, 32000), ModelEntry("mixed", true),
            ModelEntry("unknown")), ModelCatalog.parseCatalog(ProviderType.OPENAI_COMPAT, body))
    }

    @Test fun topLevelReasoningTakesPrecedenceOverNestedCapabilities() {
        val body = """{"data":[
            {"id":"explicit","reasoning":false,"capabilities":{"reasoning":true}},
            {"id":"nested","capabilities":{"reasoning":true}}
        ]}"""
        assertEquals(listOf(ModelEntry("explicit", false), ModelEntry("nested", true)),
            ModelCatalog.parseCatalog(ProviderType.OPENAI_COMPAT, body))
    }

    @Test fun geminiSkipsMalformedNamesAndRetainsValidModels() {
        val body = """{"models":[null,{"name":{}},{"name":null},{"name":""},
            {"name":"models/gemini-2.5-flash"}]}"""
        assertEquals(listOf(ModelEntry("gemini-2.5-flash")),
            ModelCatalog.parseCatalog(ProviderType.GEMINI, body))
    }

    @Test fun geminiUsesReportedThinkingAndKeepsMissingMetadataUnknown() {
        val body = """{"models":[{"name":"models/unknown"},
            {"name":"models/reasoner","thinking":true},
            {"name":"models/gemini-2.5-no-thinking","thinking":false}]}"""
        val entries = ModelCatalog.parseCatalog(ProviderType.GEMINI, body).associateBy { it.id }
        assertEquals(ModelReasoning.REPORTED, ModelReasoning.of(entries.getValue("reasoner"), ProviderType.GEMINI))
        assertEquals(ModelReasoning.UNSUPPORTED, ModelReasoning.of(entries.getValue("gemini-2.5-no-thinking"), ProviderType.GEMINI))
        assertNull(entries.getValue("unknown").reasoning)
    }

    // Trimmed from the live GET https://opencode.ai/inference/go/v1/models
    // catalog (2026-12-20): Go's three free chat models plus one embedding
    // and one decision model that must not reach the picker.
    @Test fun openCodeGoCatalogParsesFreeChatModelsAndDropsNonChatKinds() {
        val body = """{"data":[
            {"id":"beam-contributor","name":"Beam Contributor","type":"chat",
             "modalities":{"input":["text"],"output":["text"]},
             "capabilities":{"tools":{"supported":true},
               "reasoning":{"supported":true,"effort":["low","medium","high","xhigh","max"]}},
             "limit":{"context":1048576,"output":131072},
             "cost":{"text":{"input":{"price":0,"cache":{"read":0}},"output":{"price":0}}}},
            {"id":"iceman-contributor-free","name":"Iceman Contributor Free","type":"chat",
             "modalities":{"input":["text"],"output":["text"]},
             "capabilities":{"tools":{"supported":true},"reasoning":{"supported":true}},
             "limit":{"context":1048576,"input":917504,"output":131072},
             "cost":{"text":{"input":{"price":0},"output":{"price":0}}}},
            {"id":"subq-savant-1.4-free","name":"SubQ Savant 1.4 Free","type":"chat",
             "modalities":{"input":["text","image/png","application/pdf"],"output":["text"]},
             "capabilities":{"tools":{"supported":true},
               "reasoning":{"supported":true,"default":{"type":"effort","value":"high"},
                 "effort":["low","high","max"]}},
             "limit":{"context":4194304,"output":4194304},
             "cost":{"text":{"input":{"price":0},"output":{"price":0}}}},
            {"id":"kimi-k3","name":"Kimi K3","type":"chat",
             "modalities":{"input":["text"],"output":["text"]},
             "capabilities":{"tools":{"supported":true},"reasoning":{"supported":true}},
             "limit":{"context":262144,"output":65536},
             "cost":{"text":{"input":{"price":0.6},"output":{"price":2.5}}}},
            {"id":"text-embedding-3-small","name":"text-embedding-3-small","type":"embedding",
             "modalities":{"input":["text"],"output":["embedding"]},
             "capabilities":{"tools":{"supported":false},"reasoning":{"supported":false}},
             "limit":{"context":8192,"output":0},
             "cost":{"text":{"input":{"price":0.02},"output":{"price":0}}}},
            {"id":"jev-1.14","name":"Jev 1.14","type":"decision",
             "modalities":{"input":["text","image/png"],"output":["decision"]},
             "capabilities":{"tools":{"supported":false},"reasoning":{"supported":false}},
             "limit":{"context":64000},
             "cost":{"text":{"input":{"price":0.042},"output":{"price":0}}}}
        ]}"""
        val models = ModelCatalog.parseCatalog(
            ProviderType.OPENAI_COMPAT, body, OpenCodeGo.BASE_URL,
        ).associateBy { it.id }
        assertEquals(
            setOf("beam-contributor", "iceman-contributor-free", "subq-savant-1.4-free", "kimi-k3"),
            models.keys,
        )
        val beam = models.getValue("beam-contributor")
        assertEquals("Beam Contributor", beam.displayName)
        assertEquals(1048576L, beam.contextTokens)
        assertEquals(true, beam.reasoning)
        assertEquals(true, beam.reasoningReported)
        assertEquals(listOf("low", "medium", "high", "xhigh", "max"), beam.reasoningEfforts)
        assertEquals(true, beam.tools)
        assertEquals(false, beam.imageInput)
        assertEquals("Free", beam.note)

        val iceman = models.getValue("iceman-contributor-free")
        assertEquals(true, iceman.reasoning)
        assertNull(iceman.reasoningEfforts)
        assertEquals("Free", iceman.note)

        val subq = models.getValue("subq-savant-1.4-free")
        assertEquals(4194304L, subq.contextTokens)
        assertEquals(listOf("low", "high", "max"), subq.reasoningEfforts)
        assertEquals("high", subq.defaultReasoningEffort)
        assertEquals(true, subq.imageInput)
        assertEquals("Free", subq.note)

        // Paid Go models are not marked free, and a partial zero price
        // (free output only) never counts as free either.
        assertNull(models.getValue("kimi-k3").note)
        val partial = ModelCatalog.parseCatalog(ProviderType.OPENAI_COMPAT,
            """{"data":[{"id":"half","type":"chat",
              "cost":{"text":{"input":{"price":1},"output":{"price":0}}}}]}""").single()
        assertNull(partial.note)
    }

    // Trimmed from the live GET https://opencode.ai/inference/v1/models
    // catalog (2026-12-20): paid DeepSeek next to its free-tier twin. The
    // -free model only answers inside OpenCode itself, so on the
    // pay-as-you-go base it must not be labelled plain "Free".
    @Test fun openCodePayAsYouGoFreeTierModelsAreNotLabelledFree() {
        val body = """{"data":[
            {"id":"deepseek-v4.1-flash","name":"DeepSeek V4.1 Flash 1214","type":"chat",
             "modalities":{"input":["text","image/png"],"output":["text"]},
             "capabilities":{"tools":{"supported":true},
               "reasoning":{"supported":true,"effort":["low","high","max"]}},
             "limit":{"context":1000000,"output":384000},
             "cost":{"text":{"input":{"price":0.12,"cache":{"read":0.0024}},
               "output":{"price":0.48}}}},
            {"id":"deepseek-v4.1-flash-free","name":"DeepSeek V4.1 Flash 1214 Free","type":"chat",
             "modalities":{"input":["text"],"output":["text"]},
             "capabilities":{"tools":{"supported":true},"reasoning":{"supported":true}},
             "limit":{"context":200000,"output":32000},
             "cost":{"text":{"input":{"price":0},"output":{"price":0}}}}
        ]}"""
        val payg = ModelCatalog.parseCatalog(
            ProviderType.OPENAI_COMPAT, body, "https://opencode.ai/inference/openai/v1",
        ).associateBy { it.id }
        assertNull(payg.getValue("deepseek-v4.1-flash").note)
        assertEquals(
            "Free in OpenCode only",
            payg.getValue("deepseek-v4.1-flash-free").note,
        )
        // The same zero-cost entry on the Go catalog (or anywhere else)
        // really is free in this app and keeps the plain label.
        val go = ModelCatalog.parseCatalog(
            ProviderType.OPENAI_COMPAT, body, OpenCodeGo.BASE_URL,
        ).associateBy { it.id }
        assertEquals("Free", go.getValue("deepseek-v4.1-flash-free").note)
        val other = ModelCatalog.parseCatalog(
            ProviderType.OPENAI_COMPAT, body, "https://openrouter.ai/api/v1",
        ).associateBy { it.id }
        assertEquals("Free", other.getValue("deepseek-v4.1-flash-free").note)
    }

    @Test fun catalogFailureKeepsTheProviderReason() = runBlocking {
        val config = ProviderConfig("go", "OpenCode Go", ProviderType.OPENAI_COMPAT,
            OpenCodeGo.BASE_URL, "beam-contributor")
        val client = OkHttpClient.Builder().addInterceptor { chain ->
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1)
                .code(403).message("Forbidden")
                .body("""{"type":"error","error":{"type":"EntitlementError","message":"OpenCode Go subscription required."}}"""
                    .toResponseBody("application/json".toMediaType())).build()
        }.build()
        val result = ModelCatalog.listModels(config, "fixture", client)
        assertTrue(result is ModelCatalog.Result.Failed)
        val failed = result as ModelCatalog.Result.Failed
        assertEquals("HTTP 403: OpenCode Go subscription required.", failed.message)
        assertEquals(403, failed.status)
    }
}
