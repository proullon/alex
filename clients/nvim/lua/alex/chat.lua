local M = {}

local chat_buf = nil
local chat_win = nil
local chat_history = {}

-- The live SSE subscription: one per conversation, held open between turns.
local sse_job = nil
local sse_conv = nil

-- A turn is in flight. Used for two things at once: showing that Alex is
-- working, and refusing to pile up turns when :w fires repeatedly.
local pending = false
local pending_line = nil
-- What we last sent, so saving without editing sends nothing.
local last_sent = nil

local function ensure_chat_window()
  -- Si le buffer existe déjà, on le réutilise
  for _, buf in ipairs(vim.api.nvim_list_bufs()) do
    if vim.api.nvim_buf_get_name(buf):match("Alex Chat") then
      chat_buf = buf
      break
    end
  end

  if chat_win and vim.api.nvim_win_is_valid(chat_win) then
    vim.api.nvim_set_current_win(chat_win)
    vim.api.nvim_win_set_buf(chat_win, chat_buf)
    return
  end

  vim.cmd("vsplit")
  chat_win = vim.api.nvim_get_current_win()

  if not chat_buf or not vim.api.nvim_buf_is_valid(chat_buf) then
    chat_buf = vim.api.nvim_create_buf(false, true)
    vim.api.nvim_buf_set_option(chat_buf, "filetype", "markdown")
    vim.api.nvim_buf_set_option(chat_buf, "buftype", "nofile")
    vim.api.nvim_buf_set_option(chat_buf, "bufhidden", "hide")
    vim.api.nvim_buf_set_lines(chat_buf, 0, -1, false, { "### Alex Chat ---" })
    vim.api.nvim_buf_set_name(chat_buf, "Alex Chat")
  end

  vim.api.nvim_win_set_buf(chat_win, chat_buf)
end

-- append text in the chat buffer
local function append(lines)
  if not chat_buf or not vim.api.nvim_buf_is_valid(chat_buf) then return end
  vim.api.nvim_buf_set_lines(chat_buf, -1, -1, false, lines)
  vim.api.nvim_win_set_cursor(chat_win, { vim.api.nvim_buf_line_count(chat_buf), 0 })
end

-- récupère le contenu complet du buffer courant
-- Bearer token, same sources the other clients use.
local function alex_token()
  local t = vim.env.ALEX_TOKEN
  if t and t ~= "" then return t end
  local f = io.open((vim.env.HOME or "") .. "/.config/alex/token", "r")
  if not f then return nil end
  local v = vim.trim(f:read("*a") or "")
  f:close()
  if v == "" then return nil end
  return v
end

local function auth_args()
  local t = alex_token()
  if not t then return {} end
  return { "-H", "Authorization: Bearer " .. t }
end

-- The article this buffer belongs to: the Hugo page bundle when there is one,
-- otherwise the file. That is Hugo's own unit — it already groups the text with
-- its images, and it survives a post gaining an illustration halfway through.
-- Returned relative to blog_root so the key is the same from any machine.
local function article_path(blog_root)
  local file = vim.api.nvim_buf_get_name(0)
  if file == "" then return nil end
  local key = file
  if file:match("/index%.md$") then
    key = file:gsub("/index%.md$", "")
  end
  if blog_root and blog_root ~= "" then
    local root = blog_root:gsub("/$", "")
    if key:sub(1, #root) == root then
      key = key:sub(#root + 2)
    end
  end
  return key
end

-- One conversation per article, resolved by the daemon rather than remembered
-- here: the mapping then works from any editor on any machine.
local function resolve_conversation(cfg, path)
  if not path then return nil end
  local args = { "curl", "-s", "-G", "--data-urlencode", "path=" .. path,
                 cfg.base_url .. "/conversations/by-path" }
  vim.list_extend(args, auth_args())
  local out = vim.fn.system(args)
  local ok, decoded = pcall(vim.fn.json_decode, out)
  if ok and decoded and decoded.id then return decoded.id end

  -- Not bound yet: create it, tied to this article and to the writing agent.
  local body = vim.fn.json_encode({
    title = vim.fn.fnamemodify(path, ":t"),
    path = path,
    agent_id = cfg.agent_id,
    backend = "ollama",
    model = cfg.model,
  })
  local cargs = { "curl", "-s", "-X", "POST", cfg.base_url .. "/conversations",
                  "-H", "Content-Type: application/json", "-d", body }
  vim.list_extend(cargs, auth_args())
  local cout = vim.fn.system(cargs)
  local cok, created = pcall(vim.fn.json_decode, cout)
  if cok and created and created.id then return created.id end
  return nil
end

-- Render one event from the conversation stream.
--
-- The panel is a passive view of the conversation: everything it shows arrives
-- here, including replies to messages sent from another client. That is the
-- point — the user types in the editor and the answer lands in the pane.
-- Show that a turn is running. A prose agent emits nothing between the send
-- and its reply, so without this the pane looks broken for 3 to 30 seconds.
local function mark_pending()
  pending = true
  append({ "", "*[Alex réfléchit…]*" })
  pending_line = vim.api.nvim_buf_line_count(chat_buf) - 1
end

-- Replace the indicator with nothing once the turn resolves. Guarded on the
-- line still being the marker: the user may have scrolled or the buffer may
-- have been rewritten, and blindly deleting a line would eat a reply.
local function clear_pending()
  pending = false
  if pending_line and chat_buf and vim.api.nvim_buf_is_valid(chat_buf) then
    local ok, lines = pcall(vim.api.nvim_buf_get_lines, chat_buf, pending_line, pending_line + 1, false)
    if ok and lines[1] and lines[1]:match("réfléchit") then
      pcall(vim.api.nvim_buf_set_lines, chat_buf, pending_line, pending_line + 1, false, {})
    end
  end
  pending_line = nil
end

local function render_event(ev)
  if ev.type == "joined" then
    append({ "", "*" .. (ev.message or "joined") .. "*" })
  elseif ev.type == "reply" then
    clear_pending()
    local secs = ev.elapsed_ms and (" (%.1fs)"):format(ev.elapsed_ms / 1000) or ""
    local lines = { "", "Alex:" .. secs }
    for line in (ev.content or ""):gmatch("[^\r\n]+") do
      table.insert(lines, line)
    end
    append(lines)
  elseif ev.type == "error" then
    clear_pending()
    append({ "", "*[erreur] " .. (ev.message or "") .. "*" })
  elseif ev.type == "classification" then
    append({ "", ("*[classification: %s]*"):format(ev.delegate and "agent" or "chat") })
  elseif ev.type == "tool_call" then
    append({ ("*[outil] %s*"):format(ev.command or "") })
  end
  -- Anything else is deliberately not rendered: the stream carries a lot of
  -- detail that is useful in the moulinette reports and noise in a writing pane.
end

-- Stop watching. Called before switching conversations, so two streams never
-- write into the same panel.
function M.unsubscribe()
  if sse_job then
    pcall(vim.fn.jobstop, sse_job)
    sse_job = nil
    sse_conv = nil
  end
end

-- Hold the conversation's event stream open.
--
-- Idempotent for the same conversation: re-running :AlexChat must not stack
-- subscriptions, which would duplicate every line in the pane.
function M.subscribe(cfg, conv_id)
  if not conv_id then return end
  if sse_job and sse_conv == conv_id then return end
  M.unsubscribe()

  local args = { "curl", "-sN", ("%s/conversations/%d/events"):format(cfg.base_url, conv_id) }
  vim.list_extend(args, auth_args())

  sse_conv = conv_id
  sse_job = vim.fn.jobstart(args, {
    stdout_buffered = false,
    on_stdout = function(_, data)
      for _, line in ipairs(data or {}) do
        local payload = line:match("^data: (.+)$")
        if payload then
          local ok, ev = pcall(vim.fn.json_decode, payload)
          if ok and type(ev) == "table" then
            vim.schedule(function() render_event(ev) end)
          end
        end
      end
    end,
    on_exit = function()
      -- Only report a drop if it was still the active stream: unsubscribe()
      -- kills the job deliberately when switching articles.
      if sse_job then
        vim.schedule(function() append({ "", "*[flux interrompu]*" }) end)
        sse_job = nil
        sse_conv = nil
      end
    end,
  })
end

local function get_buffer_content()
  local lines = vim.api.nvim_buf_get_lines(0, 0, -1, false)
  return table.concat(lines, "\n")
end

-- lit une entrée utilisateur via input()
local function prompt_user()
  return vim.fn.input("You: ")
end

-- Send without waiting for the answer.
--
-- The reply comes back on the SSE stream, so rendering the POST body too would
-- print everything twice. The daemon finishes the turn whether or not this
-- request is still connected, so nothing is lost by not reading it.
function M.send(cfg, conv_id, message, context)
  local body = vim.fn.json_encode({
    conversation_id = conv_id,
    content = context
        and string.format("Context:\n%s\n\nUser message:\n%s", context, message)
      or message,
  })

  local args = {
    "curl", "-s", "-o", "/dev/null", "-X", "POST", cfg.base_url .. "/chat",
    "-H", "Content-Type: application/json",
  }
  vim.list_extend(args, auth_args())
  table.insert(args, "-d")
  table.insert(args, body)

  mark_pending()
  vim.fn.jobstart(args, {
    on_stderr = function(_, err)
      local text = table.concat(err or {}, "\n"):gsub("%s+$", "")
      if text ~= "" then
        vim.schedule(function()
          clear_pending()
          append({ "", "*[erreur] " .. text .. "*" })
        end)
      end
    end,
  })
end

-- Bind the current buffer to its article's conversation and start watching it.
-- Returns the conversation id, or nil.
function M.attach(cfg)
  local path = article_path(cfg.blog_root)
  ensure_chat_window()

  local conv_id = resolve_conversation(cfg, path)
  if not conv_id then
    append({ "", "*[aucune conversation pour ce buffer]*" })
    return nil
  end

  if conv_id ~= M.current_conversation then
    append({ "", ("--- %s (conversation %d) ---"):format(path or "?", conv_id) })
    M.current_conversation = conv_id
  end
  M.subscribe(cfg, conv_id)
  return conv_id
end

function M.open_chat(cfg)
  local context = get_buffer_content()
  local conv_id = M.attach(cfg)

  local message = prompt_user()
  if message == "" then
    append({ "", "*[vide]*" })
    return
  end

  append({ "", "You: " .. message })
  last_sent = context
  M.send(cfg, conv_id, message, context)
end

-- Called on :w. Sends the article so the agent can react to what changed.
-- Only fires when the panel is already watching this buffer's conversation:
-- saving an unrelated file must not start a conversation.
function M.on_save(cfg)
  if not sse_job then return end
  local path = article_path(cfg.blog_root)
  if not path then return end
  local conv_id = M.current_conversation
  if not conv_id then return end

  -- One turn at a time. Saving is a reflex — :w every few seconds would queue
  -- turns that each take seconds of GPU, and they would arrive out of order and
  -- long after the text they describe.
  if pending then
    return
  end

  -- Nothing changed since the last send: :w after a read-through should cost
  -- nothing.
  local content = get_buffer_content()
  if content == last_sent then
    return
  end
  last_sent = content

  append({ "", "*[sauvegarde envoyée]*" })
  M.send(cfg, conv_id, "Je viens de sauvegarder. Voici l'état du texte.", content)
end

return M
