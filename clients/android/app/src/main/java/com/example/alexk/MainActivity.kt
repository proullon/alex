package com.example.alexk

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import com.example.alexk.network.SettingsStore
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Menu
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.example.alexk.model.Agent
import com.example.alexk.model.Conversation
import com.example.alexk.model.ConversationTask
import com.example.alexk.model.Message
import com.example.alexk.network.ApiService
import kotlinx.coroutines.launch
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.combinedClickable
import androidx.compose.ui.Alignment
import androidx.compose.ui.graphics.Color
import com.mikepenz.markdown.m3.Markdown
import com.mikepenz.markdown.m3.markdownColor
import com.mikepenz.markdown.m3.markdownTypography
import androidx.compose.ui.text.font.FontFamily
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import org.json.JSONObject

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Before setContent: the first composition already fires requests.
        com.example.alexk.network.SettingsStore.init(this)
        setContent { AlexTheme { AlexkApp() } }
    }
}

/** Alex's palette, applied.
 *
 * There was no MaterialTheme wrapper at all, so the app ran Compose's default
 * purple while the terminal and the web page used the derived palette. The
 * schemes come from `alex.yaml` through tessera (`make palette`); nothing here
 * names a colour.
 */
@Composable
fun AlexTheme(content: @Composable () -> Unit) {
    val dark = androidx.compose.foundation.isSystemInDarkTheme()
    MaterialTheme(
        colorScheme = if (dark) com.example.alexk.ui.TesseraBenchScheme
                      else com.example.alexk.ui.TesseraNoonScheme,
        content = content,
    )
}

/** The nth speaker's hue, from the series of the scheme on screen.
 *
 * One series cannot serve both grounds: the night voices reach 7.2:1 on the
 * dark scheme and 2:1 on the light one, which is what this app drew until
 * 0.35.70.
 */
@Composable
fun voice(index: Int): androidx.compose.ui.graphics.Color =
    if (androidx.compose.foundation.isSystemInDarkTheme()) com.example.alexk.ui.tesseraBenchSeries(index)
    else com.example.alexk.ui.tesseraNoonSeries(index)

@OptIn(ExperimentalMaterial3Api::class, ExperimentalFoundationApi::class)
@Composable
fun AlexkApp() {
    val scope = rememberCoroutineScope()
    var messages by remember { mutableStateOf(listOf<Message>()) }
    var input by remember { mutableStateOf("") }
    val listState = rememberLazyListState()

    var conversations by remember { mutableStateOf(listOf<Conversation>()) }
    var selectedConversation by remember { mutableStateOf<Conversation?>(null) }
    val drawerState = rememberDrawerState(initialValue = DrawerValue.Closed)
    var showNewDialog by remember { mutableStateOf(false) }
    var showServerDialog by remember { mutableStateOf(SettingsStore.unset()) }
    var serverDraft by remember { mutableStateOf(SettingsStore.baseUrl()) }
    var newConversationTitle by remember { mutableStateOf("") }
    var agents by remember { mutableStateOf(listOf<Agent>()) }
    // Derived so it follows the roster without a second fetch or a stale copy.
    val agentNames = remember(agents) { agents.associate { it.id to it.name } }
    // Who is in the conversation, and who is answering right now. Both belong
    // to the conversation rather than to this client: another device posting to
    // it makes agents think here too.
    var participants by remember { mutableStateOf(listOf<String>()) }
    // Server-side state, like the participants: tasks are written by agents
    // this device never spoke to and by the planner, so they are fetched
    // rather than accumulated from the stream.
    var tasks by remember { mutableStateOf(listOf<ConversationTask>()) }
    var thinking by remember { mutableStateOf(listOf<String>()) }

    // Chat state
    var statusText by remember { mutableStateOf("") }

    // Delete confirmation
    var conversationToDelete by remember { mutableStateOf<Conversation?>(null) }

    // Load conversations on launch
    LaunchedEffect(Unit) {
        ApiService.lastError = null
        conversations = ApiService.getConversations()
        // Say why the list is empty rather than implying there is nothing to
        // show. An unreachable daemon and an empty account look identical
        // otherwise -- which is exactly how the TUI hid a 401.
        ApiService.lastError?.let { statusText = "Chargement impossible : $it" }
        if (conversations.isNotEmpty() && selectedConversation == null) {
            selectedConversation = conversations.first()
        }
    }

    // Single place that pulls the conversation from the daemon. The daemon's
    // SQLite is the source of truth: a reply written while the app was away
    // only becomes visible by re-reading it, never by holding a connection.
    // `tool` rows are the trace of how an answer was produced — the coding
    // agent's raw result, the resumer's output, the planner's steps. They stay
    // in the database, where they are worth having when something goes wrong,
    // but they are not the conversation: one of them duplicated the reply that
    // followed a second later, and an `AGENT_FAILED:` record ran to 22 KB of
    // machine text between two human lines.
    fun List<Message>.readable(): List<Message> = filter { it.role != "tool" }

    suspend fun reloadHistory() {
        val conv = selectedConversation
        messages = try {
            if (conv != null) {
                ApiService.getHistory(conversationId = conv.id).readable().reversed()
            } else {
                ApiService.getHistory().readable().reversed()
            }
        } catch (e: Exception) {
            messages
        }
    }

    // Load history when selected conversation changes
    LaunchedEffect(selectedConversation?.id) {
        reloadHistory()
    }

    // Subscribe for as long as the conversation is open, not for the duration
    // of a send. The daemon's bus outlives a turn, so a reply produced by an
    // agent nobody is waiting on still reaches the screen -- and a message
    // posted from another device shows up here too.
    suspend fun reloadParticipants() {
        val convId = selectedConversation?.id ?: return
        participants = ApiService.getConversationAgents(convId)
            .map { id -> agentNames[id] ?: "agent$id" }
        tasks = ApiService.getConversationTasks(convId)
    }

    LaunchedEffect(selectedConversation?.id, agentNames) {
        // Cleared first: the previous conversation's banner must not linger
        // while the new one is being fetched.
        participants = emptyList()
        thinking = emptyList()
        tasks = emptyList()
        reloadParticipants()
    }

    LaunchedEffect(selectedConversation?.id) {
        val convId = selectedConversation?.id ?: return@LaunchedEffect
        ApiService.subscribeEvents(convId) { type, data ->
            // An event from a conversation we have already left must not touch
            // this screen. The subscription is cancelled on a switch, but a
            // stream parked in a blocking read can still deliver one line
            // afterwards, and this callback writes into the *current*
            // composition's state.
            if (convId != selectedConversation?.id) return@subscribeEvents
            val eventType = runCatching { JSONObject(data).optString("type") }
                .getOrDefault("")
                .ifEmpty { type }
            when (eventType) {
                "message" -> {
                    // Reload rather than append: the server's history is the one
                    // account, and it reconciles the optimistic local echo. An
                    // @mention may also have added an agent, so the banner has
                    // to follow.
                    scope.launch {
                        reloadHistory()
                        reloadParticipants()
                    }
                    statusText = ""
                }
                "thinking" -> {
                    thinking = runCatching {
                        val arr = JSONObject(data).getJSONArray("agents")
                        (0 until arr.length()).map { arr.getString(it) }
                    }.getOrDefault(emptyList())
                }
                else -> statusText = parseSseStatus(type, data)
            }
        }
    }

    // Re-read on resume. The daemon finishes a turn whether or not the app is
    // in the foreground, so leaving mid-answer and coming back must show the
    // reply that landed while we were gone.
    val lifecycleOwner = LocalLifecycleOwner.current
    // DisposableEffect, not LaunchedEffect: the observer must be removed again,
    // otherwise every conversation switch leaves another one registered and a
    // single resume triggers a reload per observer.
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                scope.launch { reloadHistory() }
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    // Auto-scroll to bottom
    LaunchedEffect(messages.size) {
        if (messages.isNotEmpty()) {
            listState.animateScrollToItem(messages.lastIndex)
        }
    }

    // Fetch agents on launch and when dialog opens
    LaunchedEffect(Unit) {
        agents = ApiService.getAgents()
    }

    if (showServerDialog) {
        AlertDialog(
            onDismissRequest = { showServerDialog = false },
            title = { Text("alexd server") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedTextField(
                        value = serverDraft,
                        onValueChange = { serverDraft = it },
                        label = { Text("Base URL") },
                        placeholder = { Text("https://alex.example.org") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth()
                    )
                    Text(
                        "A host typed without a scheme is assumed to be https. " +
                            "Cleartext http is only permitted for localhost and the emulator's host.",
                        style = MaterialTheme.typography.bodySmall
                    )
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    SettingsStore.save(serverDraft)
                    showServerDialog = false
                    // Reload against the new host straight away, so a wrong
                    // address shows up here instead of on the next cold start.
                    scope.launch {
                        conversations = ApiService.getConversations()
                        selectedConversation = conversations.firstOrNull()
                    }
                }) {
                    Text("Save")
                }
            },
            dismissButton = {
                TextButton(onClick = { showServerDialog = false }) { Text("Cancel") }
            }
        )
    }

    // Delete confirmation dialog
    conversationToDelete?.let { conv ->
        AlertDialog(
            onDismissRequest = { conversationToDelete = null },
            title = { Text("Delete conversation") },
            text = { Text("Delete \"${conv.title}\"? This cannot be undone.") },
            confirmButton = {
                TextButton(onClick = {
                    val toDelete = conv
                    conversationToDelete = null
                    scope.launch {
                        if (ApiService.deleteConversation(toDelete.id)) {
                            conversations = ApiService.getConversations()
                            if (selectedConversation?.id == toDelete.id) {
                                selectedConversation = conversations.firstOrNull()
                            }
                        }
                    }
                }) {
                    Text("Delete", color = MaterialTheme.colorScheme.error)
                }
            },
            dismissButton = {
                TextButton(onClick = { conversationToDelete = null }) {
                    Text("Cancel")
                }
            }
        )
    }

    // New conversation dialog: a title, and nothing else.
    //
    // It used to ask for a backend, a model, a system prompt and an agent.
    // None of the four reaches anything any more — `backend` is read off the
    // model name since schema v26, `conversations.agent_id` was dropped in v21
    // because a conversation sets context while participants carry identity,
    // and a model belongs to an agent's row. The daemon accepted and ignored
    // them, so the dialog was asking questions with no consequence.
    if (showNewDialog) {
        val resetDialog = {
            showNewDialog = false
            newConversationTitle = ""
        }

        AlertDialog(
            onDismissRequest = { resetDialog() },
            title = { Text("New Conversation") },
            text = {
                OutlinedTextField(
                    value = newConversationTitle,
                    onValueChange = { newConversationTitle = it },
                    label = { Text("Title") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    if (newConversationTitle.isNotBlank()) {
                        val title = newConversationTitle
                        resetDialog()
                        scope.launch {
                            val created = ApiService.createConversation(title)
                            if (created != null) {
                                conversations = ApiService.getConversations()
                                selectedConversation = created
                            }
                        }
                    }
                }) {
                    Text("Create")
                }
            },
            dismissButton = {
                TextButton(onClick = { resetDialog() }) {
                    Text("Cancel")
                }
            }
        )
    }

    ModalNavigationDrawer(
        drawerState = drawerState,
        drawerContent = {
            ModalDrawerSheet(modifier = Modifier.width(280.dp)) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        "Conversations",
                        style = MaterialTheme.typography.titleMedium,
                        modifier = Modifier.padding(vertical = 8.dp)
                    )
                    IconButton(onClick = { showNewDialog = true }) {
                        Icon(Icons.Default.Add, contentDescription = "New conversation")
                    }
                }
                HorizontalDivider()
                LazyColumn {
                    items(conversations) { conv ->
                        NavigationDrawerItem(
                            label = {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Text(
                                        conv.title,
                                        modifier = Modifier.weight(1f)
                                    )
                                    IconButton(
                                        onClick = { conversationToDelete = conv },
                                        modifier = Modifier.size(32.dp)
                                    ) {
                                        Icon(
                                            Icons.Default.Delete,
                                            contentDescription = "Delete",
                                            modifier = Modifier.size(18.dp),
                                            tint = MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                    }
                                }
                            },
                            selected = conv.id == selectedConversation?.id,
                            onClick = {
                                selectedConversation = conv
                                scope.launch { drawerState.close() }
                            },
                            modifier = Modifier.padding(horizontal = 12.dp)
                        )
                    }
                }
            }
        }
    ) {
        Scaffold(
            topBar = {
                TopAppBar(
                    title = {
                        val conv = selectedConversation
                        if (conv != null) {
                            // The participants and their own models. Not
                            // conv.agent_id, which is only the host now, and
                            // not conv.model: that is a fallback for an agent
                            // declaring none, so showing it above a
                            // conversation with several participants named
                            // whatever was set at creation rather than what
                            // answers.
                            val roster = participants.joinToString(", ") { name ->
                                val model = agents.find { it.name == name }?.model?.firstOrNull()
                                if (model.isNullOrBlank()) name else "$name ($model)"
                            }
                            Column {
                                Text(conv.title)
                                Text(
                                    text = if (roster.isNotEmpty()) roster else "no agent",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = if (roster.isNotEmpty())
                                        MaterialTheme.colorScheme.onSurfaceVariant
                                    else
                                        MaterialTheme.colorScheme.error.copy(alpha = 0.7f)
                                )
                            }
                        } else {
                            Text("Alex v0.6.18")
                        }
                    },
                    navigationIcon = {
                        IconButton(onClick = { scope.launch { drawerState.open() } }) {
                            Icon(Icons.Default.Menu, contentDescription = "Open drawer")
                        }
                    },
                    actions = {
                        IconButton(onClick = {
                            serverDraft = SettingsStore.baseUrl()
                            showServerDialog = true
                        }) {
                            Icon(Icons.Default.Settings, contentDescription = "Server")
                        }
                    }
                )
            },
            bottomBar = {
                Column {
                    // Who is answering right now. Server-driven: with several
                    // agents on one conversation, and other devices posting to
                    // it, a local "sending" flag could neither name them nor be
                    // right.
                    if (thinking.isNotEmpty()) {
                        Text(
                            text = "${thinking.joinToString(", ")} ${if (thinking.size == 1) "is" else "are"} thinking…",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.secondary,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 2.dp)
                        )
                    }
                    // Status line for live events. The progress bar follows
                    // `thinking`, not this: every SSE type the `when` above does
                    // not name lands here — including the `joined` greeting the
                    // daemon sends on *every* subscription — and an event is
                    // news, not a turn in flight. It was only cleared by a
                    // `message`, so opening a conversation started the bar and
                    // left it running, and each reconnect greeted again.
                    if (statusText.isNotEmpty()) {
                        if (thinking.isNotEmpty()) {
                            LinearProgressIndicator(
                                modifier = Modifier.fillMaxWidth()
                            )
                        }
                        Text(
                            text = statusText,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp)
                        )
                    }
                    Row(Modifier.padding(8.dp)) {
                        TextField(
                            value = input,
                            onValueChange = { input = it },
                            modifier = Modifier.weight(1f),
                            placeholder = { Text("Your message...") },
                            enabled = true
                        )
                        Spacer(Modifier.width(8.dp))
                        Button(
                            onClick = {
                                val convId = selectedConversation?.id
                                if (input.isNotBlank() && convId != null) {
                                    val content = input
                                    input = ""

                                    // Optimistic echo. It is replaced by the
                                    // server's own copy on the next reload.
                                    messages = messages + listOf(
                                        Message(id = 0, conversation_id = convId, user = "local", role = "user", content = content, created_at = "")
                                    )

                                    // Post and move on. Nothing is disabled
                                    // while a model thinks: the message is
                                    // stored immediately and answered when the
                                    // conversation's runner gets to it, so
                                    // typing three lines in a row works.
                                    scope.launch {
                                        val id = ApiService.postMessage(content, convId)
                                        if (id == null) {
                                            // Not stored anywhere: the only case
                                            // where the text is really lost, so
                                            // it is the only one worth alarming
                                            // about.
                                            messages = messages + listOf(
                                                Message(id = 0, conversation_id = convId, user = "local", role = "error", content = "Message non envoyé", created_at = "")
                                            )
                                        } else {
                                            reloadHistory()
                                        }
                                    }
                                }
                            },
                            enabled = true
                        ) {
                            Text("Send")
                        }
                    }
                }
            }
        ) { padding ->
            Column(modifier = Modifier.fillMaxSize().padding(padding)) {
            // Above the messages rather than inside the list: the list is kept
            // scrolled to the newest message, so a panel placed in it would
            // live permanently off-screen.
            TaskPanel(tasks)
            LazyColumn(
                state = listState,
                modifier = Modifier
                    .fillMaxSize()
                    .padding(8.dp)
            ) {
                items(messages) { msg ->
                    MessageItem(msg, agentNames, participants)
                }
            }
            }
        }
    }
}

/**
 * What the conversation is carrying, above the messages.
 *
 * Nothing at all when the list is empty, so a conversation that never declared
 * anything looks exactly as it did before. Capped at four rows with a count of
 * the rest: on a phone the messages are what the screen is for, and a panel
 * that can grow without limit would take it.
 */
@Composable
fun TaskPanel(tasks: List<ConversationTask>) {
    if (tasks.isEmpty()) return
    // Open questions first, then everything else in the order the daemon sent.
    // The panel is capped at four rows on a phone, and a question waiting for
    // an answer -- possibly the reader's own -- is exactly the row that must
    // not be the one pushed under "+3 more" by tasks that are already proven.
    val shown = tasks.sortedByDescending { it.isPendingQuestion }.take(TASK_PANEL_ROWS)
    val open = tasks.count { it.status == "open" }
    val questions = tasks.count { it.kind == "question" }
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 8.dp, vertical = 4.dp)
    ) {
        Text(
            if (questions == 0) {
                "Tasks — $open open / ${tasks.size}"
            } else {
                "Tasks — $open open / ${tasks.size} · $questions question" +
                    if (questions == 1) "" else "s"
            },
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
        shown.forEach { task ->
            // The mark carries the status; the colour only reinforces it, so
            // the line still reads for anyone who cannot tell them apart.
            // A question is marked apart because what it waits for differs in
            // kind: a task waits for work, a question waits for somebody to
            // speak, and a reader scanning four rows wants to know which.
            val mark = when {
                task.isPendingQuestion -> "[?]"
                task.kind == "question" && task.status == "answered" -> "[x]"
                task.status == "proven" -> "[x]"
                task.status == "abandoned" -> "[-]"
                else -> "[ ]"
            }
            // The same code as the TUI, so one panel teaches the other: the
            // colour says what kind of row this is and the mark says whether it
            // is closed. A question is amber open or answered -- the eye that
            // learned "amber is a question" follows it down to the answer --
            // green is a task that is done, an abandoned row fades, and open
            // work stays the surface colour.
            val tint = when {
                task.kind == "question" -> TASK_QUESTION
                task.status == "proven" -> TASK_CLOSED
                task.status == "abandoned" -> MaterialTheme.colorScheme.onSurfaceVariant
                else -> MaterialTheme.colorScheme.onSurface
            }
            val owner = task.assigned_to?.takeIf { it.isNotBlank() }?.let { " -> $it" } ?: ""
            Text(
                "$mark ${task.id} ${flattened(task.title)}$owner (${task.created_by})",
                style = MaterialTheme.typography.bodySmall,
                // Wraps. It was one line with an ellipsis, which on a phone cut
                // most titles at the first few words. The four-row cap bounds
                // the panel, so wrapping cannot run away with the screen: four
                // tasks, however tall each one is.
                color = tint
            )
            // The answer on its own indented line, under the question it
            // answers. Trailing the question it read as one sentence, and the
            // question is what the eye scans for; the indent says "this belongs
            // to the row above" without the colour having to say it.
            task.answer?.trim()?.takeIf { it.isNotEmpty() }?.let { answer ->
                Text(
                    "    ${flattened(answer)}",
                    style = MaterialTheme.typography.bodySmall,
                    color = TASK_ANSWER
                )
            }
        }
        if (tasks.size > shown.size) {
            Text(
                "+${tasks.size - shown.size} more",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
        HorizontalDivider()
    }
}

/** Rows the panel shows before it starts counting the rest. */
private const val TASK_PANEL_ROWS = 4

/**
 * The task panel's row colours, matching the TUI's.
 *
 * Fixed rather than taken from the theme, because they carry meaning: amber is
 * "this row is a question" and green is "this task is done", and a palette that
 * shifts with light and dark would make the two say different things on two
 * phones. The marks carry open/closed on their own, so a reader who cannot tell
 * these apart loses nothing.
 */
private val TASK_QUESTION = Color(0xFFD79921)
private val TASK_CLOSED = Color(0xFF689D6A)
private val TASK_ANSWER = Color(0xFF458588)

/**
 * A panel row's text, on one logical line that Compose wraps.
 *
 * Nothing is cut: the row wraps and the whole thing shows. What is flattened is
 * the whitespace, so a prose answer with newlines in it does not open a hole in
 * the middle of a four-row panel -- where the breaks fall is the layout's
 * decision, not the agent's.
 */
fun flattened(text: String): String = text.split(Regex("\\s+")).filter { it.isNotEmpty() }.joinToString(" ")

/** Parse an SSE event into a short status string for the UI. */
fun parseSseStatus(type: String, data: String): String {
    return try {
        val obj = JSONObject(data)
        when {
            obj.has("type") -> {
                when (obj.optString("type")) {
                    "agent_start" -> "Agent started (${obj.optString("model", "")})"
                    "budget_exhausted" -> "Budget exhausted"
                    else -> obj.optString("type", type)
                }
            }
            type == "classification" -> {
                val delegate = obj.optBoolean("delegate", false)
                if (delegate) "Delegating to agent..." else "Direct response..."
            }
            type == "planner_classification" -> {
                val plan = obj.optBoolean("should_plan", false)
                if (plan) "Planning..." else "Executing..."
            }
            type == "planner_start" -> "Planning task..."
            type == "plan_step" -> "Step ${obj.optInt("step", 0)}: ${obj.optString("title", "")}"
            type == "plan_step_complete" -> "Step ${obj.optInt("step", 0)} complete"
            type == "tool_call" -> {
                val name = obj.optString("name", "")
                "Tool: $name"
            }
            type == "tool_result" -> {
                val exit = obj.optInt("exit_code", -1)
                if (exit == 0) "Tool OK" else "Tool failed (exit $exit)"
            }
            type == "artifact_check" -> {
                val passed = obj.optBoolean("passed", false)
                if (passed) "Check passed" else "Check failed"
            }
            type == "task_declared" -> {
                val title = obj.optString("title", "")
                // The expectation is the claim; absent means the exit code
                // decides, so there is nothing to show.
                val expected = obj.optString("expected", "")
                val proof = if (expected.isNotEmpty()) " → $expected" else ""
                // A check already green before any work is the one worth
                // flagging: finishing will prove nothing.
                if (obj.optBoolean("baseline_passed", false)) {
                    "Task: $title$proof (check already passes)"
                } else {
                    "Task: $title$proof"
                }
            }
            type == "task_proven" -> "Task proven: ${obj.optString("title", "")}"
            type == "llm_call" -> {
                val role = obj.optString("role", "")
                "LLM: $role"
            }
            type == "reply" -> "Done"
            type == "error" -> "Error: ${obj.optString("message", "")}"
            else -> type
        }
    } catch (_: Exception) {
        type
    }
}

@Composable
fun MessageItem(
    msg: Message,
    agentNames: Map<Long, String> = emptyMap(),
    participants: List<String> = emptyList(),
) {
    var isExpanded by remember { mutableStateOf(false) }

    val backgroundColor = when (msg.role) {
        "user" -> MaterialTheme.colorScheme.primary.copy(alpha = 0.1f)
        "assistant" -> MaterialTheme.colorScheme.secondary.copy(alpha = 0.1f)
        "tool" -> MaterialTheme.colorScheme.tertiary.copy(alpha = 0.08f)
        // A declared task and its proof: the structure of the work rather than
        // the work, and what a reader scanning a long conversation looks for.
        "task" -> MaterialTheme.colorScheme.tertiary.copy(alpha = 0.18f)
        else -> MaterialTheme.colorScheme.background
    }

    // The author, not the role. With several agents answering one conversation,
    // three consecutive "[assistant]" headers say nothing about who is arguing
    // with whom.
    val agentName = msg.agent_id?.takeIf { it != 0L }?.let { agentNames[it] ?: "agent$it" }
    // Same hue as the roster banner, keyed on position in the participant list
    // so a speaker looks the same everywhere -- exactly as in the TUI.
    val voice = agentName?.let { name ->
        participants.indexOf(name).takeIf { it >= 0 }?.let { voice(it) }
    }
    val roleLabel = when {
        agentName != null -> "[$agentName]"
        msg.role == "tool" -> "[tool]"
        msg.role == "task" -> "[task]"
        else -> "[${msg.role}]"
    }

    val roleColor = voice ?: when (msg.role) {
        "user" -> MaterialTheme.colorScheme.primary
        "assistant" -> MaterialTheme.colorScheme.secondary
        "tool" -> MaterialTheme.colorScheme.tertiary
        "error" -> MaterialTheme.colorScheme.error
        else -> MaterialTheme.colorScheme.onBackground
    }

    Box(
        modifier = Modifier
            .padding(vertical = 4.dp, horizontal = 8.dp)
            .background(color = backgroundColor, shape = MaterialTheme.shapes.small)
            .border(1.dp, MaterialTheme.colorScheme.onBackground, shape = MaterialTheme.shapes.small)
            .padding(16.dp)
    ) {
        Column {
            Text(
                text = roleLabel,
                style = MaterialTheme.typography.labelMedium,
                color = roleColor
            )
            Spacer(modifier = Modifier.height(4.dp))

            val displayContent = if (!isExpanded && msg.content.length > 300) {
                msg.content.take(300) + "..."
            } else {
                msg.content
            }

            // By role rather than for everything: a person's message is shown
            // as typed, because `*` and `_` in what someone wrote are their
            // characters and not formatting. The rest is produced by the
            // daemon and is markdown by construction — a shell transcript is a
            // fenced block, a declared task a heading plus its command. The
            // TUI makes the same split.
            if (msg.role == "assistant" || msg.role == "shell" || msg.role == "task") {
                Markdown(
                    content = displayContent,
                    colors = markdownColor(
                        codeBackground = Color(0xFF2B2B2B),
                        inlineCodeBackground = Color(0xFF3A3A3A),
                    ),
                    typography = markdownTypography(
                        code = MaterialTheme.typography.bodyMedium.copy(
                            fontFamily = FontFamily.Monospace,
                            color = Color(0xFFF0F0F0),
                        ),
                        inlineCode = MaterialTheme.typography.bodyMedium.copy(
                            fontFamily = FontFamily.Monospace,
                            color = Color(0xFFE8C07A),
                        ),
                    ),
                    modifier = Modifier.fillMaxWidth()
                )
            } else if (msg.role == "tool") {
                Text(
                    text = displayContent,
                    style = MaterialTheme.typography.bodySmall.copy(
                        fontFamily = FontFamily.Monospace
                    ),
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                Text(
                    text = displayContent,
                    style = MaterialTheme.typography.bodyLarge
                )
            }

            if (msg.content.length > 300) {
                TextButton(onClick = { isExpanded = !isExpanded }) {
                    Text(if (isExpanded) "Show Less" else "Show More")
                }
            }
        }
    }
}
