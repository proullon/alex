package com.example.alexk.model

import kotlinx.serialization.Serializable

@Serializable
data class Message(
    val id: Long,
    val conversation_id: Long = 0,
    val user: String,
    val role: String,
    val content: String,
    /** Who wrote it: null the human, 0 the conversation's own voice, else an agent. */
    val agent_id: Long? = null,
    val created_at: String
)

@Serializable
data class Conversation(
    val id: Long,
    val title: String,
    val backend: String,
    val model: String,
    val system_prompt: String? = null,
    val agent_id: Long? = null,
    val created_at: String = "",
    val updated_at: String = ""
)

/**
 * What the app needs out of `GET /agents`, and nothing else.
 *
 * It used to declare `image` and `system_prompt`, which the daemon dropped,
 * and `model` as a String, which became a list. Any one of the three failed
 * the whole response, so the id-to-name map stayed empty and every author
 * rendered as `agent5`, `agent6`, `agent7` — ids of agents that were in the
 * payload. A client struct that drops the whole roster over one field is worse
 * than one that drops the field: everything optional has a default, and
 * `ignoreUnknownKeys` covers the rest.
 */
@Serializable
data class Agent(
    val id: Long,
    val name: String,
    val model: List<String> = emptyList(),
    val summary: String = "",
    val tools: List<String> = emptyList()
)


/**
 * A task the conversation carries.
 *
 * `scope` is `turn` or `conversation`. Everything is displayed for now; the
 * field is here so the day an agent's own micro-steps crowd the panel, the
 * filter is a line rather than a round trip to the daemon.
 */
@Serializable
data class ConversationTask(
    val id: Long,
    val title: String,
    val status: String,
    val created_by: String,
    val assigned_to: String? = null,
    val scope: String = "conversation",
    /**
     * `task` or `question`. Questions live in the same table and arrive on the
     * same endpoint, so the panel has been listing them since v95 -- as tasks,
     * and an answered one as open, because `answered` is not `proven` and fell
     * through to the default mark.
     *
     * Defaulted, so a row written before the column existed is a task rather
     * than a blank kind matching no branch.
     */
    val kind: String = "task",
    /** What was answered, for a question. `null` while it is still open. */
    val answer: String? = null
) {
    /** A question nobody has answered yet: the one row that needs somebody. */
    val isPendingQuestion: Boolean
        get() = kind == "question" && status == "open"
}
