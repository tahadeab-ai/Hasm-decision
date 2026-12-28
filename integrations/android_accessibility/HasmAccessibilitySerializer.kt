package ai.hasm.decision.accessibility

import android.graphics.Rect
import android.view.accessibility.AccessibilityNodeInfo
import java.security.MessageDigest
import org.json.JSONArray
import org.json.JSONObject

/**
 * Serializes an Android AccessibilityNodeInfo tree into Hasm-decision's
 * strict ui_state.schema.json contract with Arabic RTL bounds and SHA-256 screen_hash.
 */
object HasmAccessibilitySerializer {
    fun serialize(
        root: AccessibilityNodeInfo,
        screenId: String,
        stateVersion: String,
        isRtl: Boolean = true
    ): JSONObject {
        val nodes = JSONArray()
        collectNodes(root, nodes, 0)
        val canonicalHash = sha256Hex(nodes.toString())

        return JSONObject().apply {
            put("screen_id", screenId)
            put("platform", "android_accessibility")
            put("rtl", isRtl)
            put("screen_hash", "sha256:$canonicalHash")
            put("state_version", stateVersion)
            put("nodes", nodes)
        }
    }

    private fun collectNodes(node: AccessibilityNodeInfo?, out: JSONArray, index: Int) {
        if (node == null) return
        val rect = Rect()
        node.getBoundsInScreen(rect)
        val label = (node.text ?: node.contentDescription ?: "").toString().trim()
        if (label.isNotEmpty() || node.isClickable || node.isEditable) {
            val obj = JSONObject().apply {
                put("node_id", node.viewIdResourceName ?: "node_${out.length()}_$index")
                put("role", node.className?.toString() ?: "view")
                put("label", if (label.isNotEmpty()) label else "unlabeled")
                put("bounds_xyxy", JSONArray(listOf(rect.left, rect.top, rect.right, rect.bottom)))
                put("clickable", node.isClickable)
                put("editable", node.isEditable)
                put("enabled", node.isEnabled)
                put("risk_tier", 0)
                put("is_sensitive", false)
            }
            out.put(obj)
        }
        for (i in 0 until node.childCount) {
            collectNodes(node.getChild(i), out, i)
        }
    }

    private fun sha256Hex(input: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(input.toByteArray(Charsets.UTF_8))
        return digest.joinToString("") { "%02x".format(it) }
    }
}
