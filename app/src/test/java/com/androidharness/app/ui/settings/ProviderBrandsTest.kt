package com.androidharness.app.ui.settings

import com.androidharness.app.llm.ProviderType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ProviderBrandsTest {
    private val brands = ProviderBrands.filterNotNull()

    @Test fun a2agentSitsAtTheVeryTopAndIsTheOnlyPinnedBrand() {
        assertEquals("A2Agent", brands.first().label)
        assertEquals(listOf("A2Agent"), brands.filter { it.pinned }.map { it.label })
        assertEquals("OpenRouter", brands.drop(1).first().label)
    }

    @Test fun a2agentUsesTheGatewayRootThatServesChatCompletionsAndModelsApi() {
        val a2agent = brands.single { it.label == "A2Agent" }
        assertEquals(ProviderType.OPENAI_COMPAT, a2agent.type)
        // The request URL is baseUrl + /chat/completions, so the version prefix
        // belongs in the stored base URL.
        assertEquals("https://api.a2agent.me/v1", a2agent.baseUrl)
        assertTrue(a2agent.needsKey)
        assertNotNull("A new brand needs its badge", a2agent.badge)
    }

    @Test fun openAiCompatibleBrandsStoreACompleteV1BaseUrl() {
        brands.filter { it.type == ProviderType.OPENAI_COMPAT }.forEach {
            assertTrue("${it.label} must end at /v1", it.baseUrl.trimEnd('/').endsWith("/v1"))
        }
    }

    @Test fun curatedBrandsStayListableDespiteTheFetchedDirectory() {
        // These are compiled in, so a fetched models.dev refresh can never
        // remove or reorder them, and every row needs a unique key.
        assertEquals(brands.size, brands.map { it.label }.distinct().size)
        assertTrue(brands.size >= 11)
    }

    @Test fun openCodeBrandIsPayAsYouGoWithDeepSeekDefault() {
        val payg = brands.single { it.label == "OpenCode" }
        assertEquals(ProviderType.OPENAI_COMPAT, payg.type)
        // Pay-as-you-go lives under /inference, Go under /inference/go; a
        // Console key without a Go subscription only works on this one.
        assertEquals("https://opencode.ai/inference/openai/v1", payg.baseUrl)
        assertTrue(payg.needsKey)
        // Paid DeepSeek, not the -free variant that 403s outside OpenCode.
        assertEquals("deepseek-v4.1-flash", payg.suggestedModel)
    }

    @Test fun openCodeGoBrandsUseTheGoCatalogBaseAndFreeDefaults() {
        val go = brands.single { it.label == "OpenCode Go" }
        assertEquals(ProviderType.OPENAI_COMPAT, go.type)
        // The Zen base cannot serve Go models; Go lives under /inference/go.
        assertEquals("https://opencode.ai/inference/go/openai/v1", go.baseUrl)
        assertTrue(go.needsKey)
        assertEquals("beam-contributor", go.suggestedModel)

        val responses = brands.single { it.label == "OpenCode Go (Responses)" }
        assertEquals(ProviderType.OPENAI_RESPONSES, responses.type)
        assertEquals(go.baseUrl, responses.baseUrl)
        assertTrue(responses.needsKey)
        assertEquals("subq-savant-1.4-free", responses.suggestedModel)
    }
}
