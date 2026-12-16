local M = {}
local chat = require("alex.chat")

-- What a plugin configured with nothing does. Read by setup() and by cfg()
-- alike, so the two cannot drift: they once differed by a missing
-- `send_on_save`, and saving worked only by accident.
local defaults = {
  base_url = "http://127.0.0.1:8080",
  -- The agent a conversation is opened with, by id. Ids are per database, so
  -- there is no default: nil is a plain chat with no persona.
  agent_id = nil,
  model = "qwen3.5:9b",
  -- Article paths are stored relative to this, so the conversation binding
  -- is the same from any machine. Nil stores them absolute.
  blog_root = nil,
  -- Critique on :w, while the panel is attached.
  send_on_save = true,
}

function M.setup(opts)
  M.config = vim.tbl_extend("force", defaults, opts or {})
end

local function cfg()
  return M.config or defaults
end

-- :AlexChat — bind this buffer to its article's conversation, watch the
-- stream, and ask a question.
vim.api.nvim_create_user_command("AlexChat", function()
  chat.open_chat(cfg())
end, { desc = "Ouvre le chat avec Alex" })

-- :AlexAttach — open the panel and start watching without sending anything,
-- for when you want the pane there while you write.
vim.api.nvim_create_user_command("AlexAttach", function()
  chat.attach(cfg())
end, { desc = "Ouvre le panneau Alex et suit la conversation" })

-- :AlexDetach — stop watching. The conversation itself is untouched.
vim.api.nvim_create_user_command("AlexDetach", function()
  chat.unsubscribe()
end, { desc = "Arrête de suivre la conversation" })

-- Send the article on save, but only while the panel is attached: writing any
-- other file must not start a conversation behind your back.
vim.api.nvim_create_autocmd("BufWritePost", {
  pattern = "*.md",
  callback = function()
    local c = cfg()
    if c.send_on_save == false then return end
    chat.on_save(c)
  end,
  desc = "Envoie l'article à Alex à la sauvegarde",
})

return M
