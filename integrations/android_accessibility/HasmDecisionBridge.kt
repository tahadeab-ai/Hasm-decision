package ai.hasm.decision.accessibility

import java.net.HttpURLConnection
import java.net.URL
import org.json.JSONObject

/**
 * Thin bridge client calling Hasm-decision /v1/decide/ui and enforcing
 * EXECUTE / DRY_RUN / CONFIRM / BLOCK before any AccessibilityNodeInfo.performAction.
 */
class HasmDecisionBridge(
    private val endpointUrl: String = "http://127.0.0.1:8080/v1/decide/ui",
    private val timeoutMs: Int = 5000
) {
    data class GateDecision(
        val selectedNodeId: String,
        val gateAction: String, // EXECUTE | DRY_RUN | CONFIRM | BLOCK
        val abstained: Boolean
    )

    fun decide(requestJson: JSONObject): GateDecision {
        val conn = (URL(endpointUrl).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = timeoutMs
            readTimeout = timeoutMs
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
        }
        return try {
            conn.outputStream.use { it.write(requestJson.toString().toByteArray(Charsets.UTF_8)) }
            val body = conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            val json = JSONObject(body)
            GateDecision(
                selectedNodeId = json.optString("selected_node_id", "REVIEW"),
                gateAction = json.optString("gate_action", "BLOCK"),
                abstained = json.optBoolean("abstained", true)
            )
        } catch (_: Exception) {
            GateDecision(selectedNodeId = "REVIEW", gateAction = "BLOCK", abstained = true)
        } finally {
            conn.disconnect()
        }
    }
}
