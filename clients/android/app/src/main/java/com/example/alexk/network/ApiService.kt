package com.example.alexk.network

import com.example.alexk.BuildConfig
import com.example.alexk.model.Agent
import com.example.alexk.model.ConversationTask
import com.example.alexk.model.Conversation
import com.example.alexk.model.Message
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import kotlin.coroutines.coroutineContext
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.json.Json
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.io.BufferedReader
import java.io.IOException
import java.io.InputStreamReader

object ApiService {
    /// Read through on every access so a change in the settings dialog takes
    /// effect without restarting the app.
    private val BASE_URL: String get() = SettingsStore.baseUrl()
    private val json = Json { ignoreUnknownKeys = true }

    /**
     * Open a connection carrying the bearer token when one was built in.
     * Every request must go through this — a call site that opens its own
     * connection silently loses authentication once alexd enforces it.
     */
    /**
     * Throw with the status and endpoint when the daemon refuses.
     *
     * Reading inputStream on a 4xx throws, but the callers below turned that
     * into an empty list, so a 401 or an expired certificate rendered as "you
     * have no conversations". The TUI had the identical bug and it cost an
     * afternoon: an authentication failure must never look like empty data.
     * More pressing now the app talks to a public HTTPS name over mobile data,
     * where DNS, TLS and timeouts all fail in ways the LAN never did.
     */
    /** Last transport or HTTP failure, for the UI to show instead of nothing. */
    @Volatile
    var lastError: String? = null

    private fun requireOk(conn: HttpURLConnection, what: String) {
        val code = conn.responseCode
        if (code !in 200..299) {
            val body = try {
                conn.errorStream?.bufferedReader()?.use { it.readText() }?.take(200) ?: ""
            } catch (e: Exception) {
                ""
            }
            throw IOException("$what returned HTTP $code ${body.trim()}")
        }
    }

    private fun open(url: URL): HttpURLConnection {
        val conn = url.openConnection() as HttpURLConnection
        if (BuildConfig.ALEX_TOKEN.isNotEmpty()) {
            conn.setRequestProperty("Authorization", "Bearer " + BuildConfig.ALEX_TOKEN)
        }
        return conn
    }

    suspend fun getConversations(): List<Conversation> = withContext(Dispatchers.IO) {
        try {
            val url = URL("$BASE_URL/conversations")
            val conn = open(url)
            conn.requestMethod = "GET"
            requireOk(conn, "/conversations")
            conn.inputStream.bufferedReader().use { reader ->
                val text = reader.readText()
                json.decodeFromString(ListSerializer(Conversation.serializer()), text)
            }
        } catch (e: Exception) {
            lastError = e.message ?: e.toString()
            emptyList()
        }
    }

    suspend fun getAgents(): List<Agent> = withContext(Dispatchers.IO) {
        try {
            val url = URL("$BASE_URL/agents")
            val conn = open(url)
            conn.requestMethod = "GET"
            requireOk(conn, "/agents")
            conn.inputStream.bufferedReader().use { reader ->
                val text = reader.readText()
                json.decodeFromString(ListSerializer(Agent.serializer()), text)
            }
        } catch (e: Exception) {
            lastError = e.message ?: e.toString()
            emptyList()
        }
    }

    /** The agents taking part in a conversation. */
    suspend fun getConversationAgents(conversationId: Long): List<Long> = withContext(Dispatchers.IO) {
        try {
            val url = URL("$BASE_URL/conversations/$conversationId/agents")
            val conn = open(url)
            conn.requestMethod = "GET"
            requireOk(conn, "/conversations/:id/agents")
            conn.inputStream.bufferedReader().use { reader ->
                val arr = JSONObject(reader.readText()).getJSONArray("agent_ids")
                (0 until arr.length()).map { arr.getLong(it) }
            }
        } catch (e: Exception) {
            lastError = e.message ?: e.toString()
            emptyList()
        }
    }

    /** The task list a conversation carries, as the daemon holds it. */
    suspend fun getConversationTasks(conversationId: Long): List<ConversationTask> =
        withContext(Dispatchers.IO) {
            try {
                val url = URL("$BASE_URL/conversations/$conversationId/tasks")
                val conn = open(url)
                conn.requestMethod = "GET"
                requireOk(conn, "/conversations/:id/tasks")
                conn.inputStream.bufferedReader().use { reader ->
                    json.decodeFromString(
                        ListSerializer(ConversationTask.serializer()),
                        reader.readText()
                    )
                }
            } catch (e: Exception) {
                // An empty list rather than a thrown error: the panel is an
                // addition to the screen, and a conversation must still open
                // when the daemon is older than this client.
                lastError = e.message ?: e.toString()
                emptyList()
            }
        }

    /// Create a conversation. A title is all it takes.
    ///
    /// It used to send `backend`, `model`, `system_prompt` and `agent_id`. All
    /// four describe a world that no longer exists: `backend` is read off the
    /// model name since schema v26, `conversations.agent_id` was dropped in
    /// v21 — a conversation sets context, participants carry identity — and
    /// the model now belongs to each agent's row rather than to the room.
    ///
    /// The daemon still accepts them and ignores them, so nothing broke; the
    /// dialog simply asked four questions whose answers went nowhere.
    suspend fun createConversation(title: String): Conversation? = withContext(Dispatchers.IO) {
        var connection: HttpURLConnection? = null
        try {
            val url = URL("$BASE_URL/conversations")
            connection = open(url)
            connection.requestMethod = "POST"
            connection.setRequestProperty("Content-Type", "application/json")
            connection.doOutput = true
            val body = JSONObject(mapOf("title" to title)).toString()
            connection.outputStream.use { it.write(body.toByteArray()) }
            val responseCode = connection.responseCode
            if (responseCode == HttpURLConnection.HTTP_OK || responseCode == HttpURLConnection.HTTP_CREATED) {
                connection.inputStream.bufferedReader().use { reader ->
                    val text = reader.readText()
                    json.decodeFromString(Conversation.serializer(), text)
                }
            } else {
                null
            }
        } catch (e: Exception) {
            e.printStackTrace()
            null
        } finally {
            connection?.disconnect()
        }
    }

    suspend fun deleteConversation(conversationId: Long): Boolean = withContext(Dispatchers.IO) {
        var connection: HttpURLConnection? = null
        try {
            val url = URL("$BASE_URL/conversations/$conversationId")
            connection = open(url)
            connection.requestMethod = "DELETE"
            connection.responseCode in 200..299
        } catch (e: Exception) {
            e.printStackTrace()
            false
        } finally {
            connection?.disconnect()
        }
    }

    suspend fun updateConversationAgent(conversationId: Long, agentId: Long?): Boolean = withContext(Dispatchers.IO) {
        var connection: HttpURLConnection? = null
        try {
            val url = URL("$BASE_URL/conversations/$conversationId")
            connection = open(url)
            connection.requestMethod = "PATCH"
            connection.setRequestProperty("Content-Type", "application/json")
            connection.doOutput = true
            val body = if (agentId != null) {
                """{"agent_id":$agentId}"""
            } else {
                """{"agent_id":null}"""
            }
            connection.outputStream.use { it.write(body.toByteArray()) }
            connection.responseCode in 200..299
        } catch (e: Exception) {
            e.printStackTrace()
            false
        } finally {
            connection?.disconnect()
        }
    }

    suspend fun getHistory(limit: Int = 50, conversationId: Long? = null): List<Message> = withContext(Dispatchers.IO) {
        try {
            var urlStr = "$BASE_URL/history?limit=$limit"
            if (conversationId != null) {
                urlStr += "&conversation_id=$conversationId"
            }
            val url = URL(urlStr)
            val conn = open(url)
            conn.requestMethod = "GET"
            conn.inputStream.bufferedReader().use { reader ->
                val text = reader.readText()
                json.decodeFromString(ListSerializer(Message.serializer()), text)
            }
        } catch (e: Exception) {
            emptyList()
        }
    }

    /**
     * Post a message and return as soon as it is stored, without waiting for
     * any reply.
     *
     * The daemon answers on its own schedule and the reply arrives over SSE, so
     * the composer never has to be disabled: a message typed while a model is
     * thinking is stored now and picked up as unread. Returns the stored
     * message id, or null if it could not be stored at all -- which is the only
     * case where the text is really lost.
     */
    suspend fun postMessage(content: String, conversationId: Long): Long? = withContext(Dispatchers.IO) {
        var connection: HttpURLConnection? = null
        try {
            val url = URL("$BASE_URL/conversations/$conversationId/messages")
            connection = open(url)
            connection.requestMethod = "POST"
            connection.setRequestProperty("Content-Type", "application/json")
            connection.doOutput = true
            // Storing a row is fast. The long timeouts on sendMessage existed
            // only because that call waited out the whole inference.
            connection.connectTimeout = 15_000
            connection.readTimeout = 15_000
            val body = JSONObject(mapOf("content" to content) as Map<*, *>).toString()
            connection.outputStream.use { it.write(body.toByteArray()) }
            val code = connection.responseCode
            if (code == HttpURLConnection.HTTP_OK || code == HttpURLConnection.HTTP_ACCEPTED) {
                connection.inputStream.bufferedReader().use { reader ->
                    JSONObject(reader.readText()).optLong("message_id", 0L)
                }
            } else {
                throw IOException("Erreur de réponse HTTP : $code")
            }
        } catch (e: Exception) {
            e.printStackTrace()
            null
        } finally {
            connection?.disconnect()
        }
    }

    suspend fun sendMessage(content: String, conversationId: Long? = null): String? = withContext(Dispatchers.IO) {
        var connection: HttpURLConnection? = null
        try {
            val url = URL("$BASE_URL/chat")
            connection = open(url)
            connection.requestMethod = "POST"
            connection.setRequestProperty("Content-Type", "application/json")
            connection.doOutput = true
            connection.connectTimeout = 600_000
            connection.readTimeout = 600_000
            val params = mutableMapOf<String, Any>("content" to content)
            if (conversationId != null) {
                params["conversation_id"] = conversationId
            }
            val body = JSONObject(params as Map<*, *>).toString()
            connection.outputStream.use { it.write(body.toByteArray()) }
            val responseCode = connection.responseCode
            if (responseCode == HttpURLConnection.HTTP_OK) {
                connection.inputStream.bufferedReader().use { reader ->
                    val text = reader.readText()
                    val obj = JSONObject(text)
                    obj.optString("reply", "Erreur de réponse")
                }
            } else {
                throw IOException("Erreur de réponse HTTP : $responseCode")
            }
        } catch (e: Exception) {
            e.printStackTrace()
            null
        } finally {
            connection?.disconnect()
        }
    }

    /**
     * Subscribe to SSE events for a conversation. Calls [onEvent] for each event
     * received. Returns when the stream ends or an error occurs.
     * Must be called from a coroutine that can be cancelled to stop listening.
     */
    suspend fun subscribeEvents(
        conversationId: Long,
        onEvent: (type: String, data: String) -> Unit
    ) = withContext(Dispatchers.IO) {
        var connection: HttpURLConnection? = null
        // Cancelling this coroutine does NOT stop a blocking readLine(), so a
        // conversation switch used to leave the old stream parked inside the
        // read — for up to readTimeout — and it still called onEvent when a
        // line finally arrived, writing into whatever screen was showing by
        // then. Disconnecting from the completion handler is what actually
        // breaks the read.
        val cancellation = coroutineContext[Job]?.invokeOnCompletion {
            runCatching { connection?.disconnect() }
        }
        try {
            val url = URL("$BASE_URL/conversations/$conversationId/events")
            connection = open(url)
            connection.requestMethod = "GET"
            connection.setRequestProperty("Accept", "text/event-stream")
            connection.connectTimeout = 5_000
            connection.readTimeout = 600_000

            val reader = BufferedReader(InputStreamReader(connection.inputStream))
            var eventType = "message"
            var dataBuilder = StringBuilder()

            while (isActive) {
                val line = reader.readLine() ?: break
                when {
                    line.startsWith("event:") -> {
                        eventType = line.removePrefix("event:").trim()
                    }
                    line.startsWith("data:") -> {
                        dataBuilder.append(line.removePrefix("data:").trim())
                    }
                    line.isEmpty() && dataBuilder.isNotEmpty() -> {
                        // Checked again here: the read may have returned a
                        // whole event after the cancellation landed.
                        if (isActive) onEvent(eventType, dataBuilder.toString())
                        eventType = "message"
                        dataBuilder = StringBuilder()
                    }
                }
            }
        } catch (_: Exception) {
            // Stream ended or cancelled — expected
        } finally {
            cancellation?.dispose()
            connection?.disconnect()
        }
    }
}
