use clap::{Parser, Subcommand};
use client::{Client, HttpError};

mod palette;
mod tui;

#[derive(Parser)]
#[command(name = "alex", about = "CLI pour le daemon alexd")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Vérifie si le daemon alexd répond
    Status,
    /// Envoie un message à alexd
    Chat {
        /// Conversation name (uses default if omitted)
        #[arg(short = 'c', long = "conversation")]
        conversation: Option<String>,

        #[arg(required = true)]
        content: Vec<String>,
    },
    History {
        #[arg(short, long, default_value_t = 10)]
        limit: i64,

        /// Conversation name (uses default if omitted)
        #[arg(short = 'c', long = "conversation")]
        conversation: Option<String>,
    },
    /// Manage agents
    Agent {
        #[command(subcommand)]
        command: AgentCommands,
    },
    /// Manage configured Ollama/GPU endpoints
    Gpu {
        #[command(subcommand)]
        command: GpuCommands,
    },
    /// Les tâches portées par une conversation
    ///
    /// Le même contrat que l'outil `conversation_task`, sans inférence : poser
    /// un plan ne coûte plus un tour de modèle par tâche.
    Task {
        #[command(subcommand)]
        command: TaskCommands,
    },
    /// Une inférence isolée : ni conversation, ni mémoire, ni trace
    ///
    /// Pour un appelant qui veut une réponse et rien d'autre — une suggestion,
    /// une reformulation. Rien n'est persisté et aucun historique n'est chargé,
    /// donc le résultat ne dépend que du prompt.
    Infer {
        /// Le modèle. Par défaut celui du daemon ; refusé s'il est hors liste.
        #[arg(short = 'm', long = "model")]
        model: Option<String>,

        /// Prompt système optionnel
        #[arg(short = 's', long = "system")]
        system: Option<String>,

        /// Plafond de tokens en sortie
        #[arg(long = "max-tokens")]
        max_tokens: Option<u32>,

        /// Laisse le modèle raisonner avant de répondre
        ///
        /// Coûteux, et risqué sur un appel unique : le raisonnement consomme le
        /// budget de sortie, et s'il l'épuise la réponse revient vide.
        #[arg(long = "think")]
        think: bool,

        #[arg(required = true)]
        prompt: Vec<String>,
    },
    /// Lance l'interface terminal interactive
    Tui,
    Attach {
        /// Conversation name (uses default if omitted)
        #[arg(short = 'c', long = "conversation")]
        conversation: Option<String>,
    },
}

#[derive(Subcommand)]
enum TaskCommands {
    /// Lister les tâches de la conversation
    List {
        #[arg(short = 'c', long = "conversation")]
        conversation: Option<String>,
    },
    /// Poser une tâche, et la déléguer si `--assign` est donné
    Add {
        /// Ce qui est à faire, en une ligne
        #[arg(required = true)]
        title: Vec<String>,

        #[arg(short = 'c', long = "conversation")]
        conversation: Option<String>,

        /// Ce qui la prouve, en une chaîne : `read_file:/workspace/x.rs`,
        /// `cargo:test`, `called:web_search`. Jamais une ligne de shell.
        #[arg(long = "check")]
        check: Option<String>,

        /// Le texte que le check doit contenir — obligatoire avec un lecteur
        /// comme `read_file`, sinon il passe dès que le fichier existe.
        #[arg(long = "expect")]
        expected_output: Option<String>,

        /// L'agent qui doit la faire. Il est adressé et répond ensuite.
        #[arg(long = "assign")]
        assign_to: Option<String>,

        /// Les tâches qu'elle attend. Elle reste muette jusqu'à ce qu'elles
        /// soient faites, puis son agent est réveillé tout seul.
        #[arg(long = "after", value_delimiter = ',')]
        after: Vec<i64>,
    },
    /// Confier une tâche existante à un agent
    Assign {
        id: i64,
        agent: String,
        #[arg(short = 'c', long = "conversation")]
        conversation: Option<String>,
    },
    /// Marquer une tâche prouvée
    Done {
        id: i64,
        #[arg(short = 'c', long = "conversation")]
        conversation: Option<String>,
    },
    /// Abandonner une tâche
    Drop {
        id: i64,
        #[arg(short = 'c', long = "conversation")]
        conversation: Option<String>,
    },
}

#[derive(Subcommand)]
enum AgentCommands {
    /// List all agents
    List,
    /// Enable an agent on a conversation
    Enable {
        /// Agent name (e.g. "command")
        agent_name: String,

        /// Conversation name (uses default if omitted)
        #[arg(short = 'c', long = "conversation")]
        conversation: Option<String>,
    },
    /// Disable an agent globally (it remains configured and visible in `list`)
    Disable {
        /// Agent name (e.g. "command")
        agent_name: String,
    },
    /// Update an agent's configuration
    Update {
        /// Agent name (e.g. "command")
        agent_name: String,

        /// Set the LLM model for this agent
        #[arg(long)]
        model: Option<String>,

        /// Set inference power: extra-fast, fast, normal, intense or extra-intense
        #[arg(long)]
        power_mode: Option<String>,
    },
    /// Force-start an agent container for a conversation
    Start {
        /// Conversation name (uses default if omitted)
        #[arg(short = 'c', long = "conversation")]
        conversation: Option<String>,
    },
    /// Set the whole list of agents taking part in a conversation
    ///
    /// Every agent named here answers each new message. Pass no name to empty
    /// the list and return the conversation to plain chat.
    Participants {
        /// Agent names, e.g. `alex agent participants sre companion`
        agent_names: Vec<String>,

        /// Conversation name (uses default if omitted)
        #[arg(short = 'c', long = "conversation")]
        conversation: Option<String>,
    },
}

#[derive(Subcommand)]
enum GpuCommands {
    /// List configured GPU endpoints and their current status
    List,
    /// Enable an endpoint for new inference requests
    Enable { name: String },
    /// Disable an endpoint; running inference is allowed to drain
    Disable { name: String },
}

/// The conversation `name` addresses, created when no conversation carries
/// that title; the default one when no name is given.
///
/// Naming a conversation that did not exist yet used to print the whole list
/// of titles and exit 0, so every caller had to `POST /conversations` by hand
/// before it could say a word -- two round trips to send one message, and a
/// script had to parse a list to find out which. `-c` names the conversation a
/// message belongs to, and an empty conversation is the right starting state
/// for one about to receive its first message, so creating it is what the flag
/// already meant.
///
/// Six call sites resolved a conversation by copying the same block; the
/// default branch of two of them indexed `convs[0]` and panicked on a daemon
/// with no conversation at all. That branch creates one here instead.
async fn resolve_conversation(
    client: &Client,
    name: Option<&str>,
) -> anyhow::Result<api::Conversation> {
    let convs = client.list_conversations().await?;

    let wanted = name.unwrap_or("default");
    if let Some(name) = name {
        if let Some(found) = convs.iter().find(|c| c.title.eq_ignore_ascii_case(name)) {
            return Ok(found.clone());
        }
    } else if let Some(found) = convs.iter().find(|c| c.id == 1).or_else(|| convs.first()) {
        return Ok(found.clone());
    }

    let created = client
        .create_conversation(&api::CreateConversationRequest {
            title: Some(wanted.to_string()),
            ..Default::default()
        })
        .await?;
    eprintln!(
        "# created conversation '{}' (id {})",
        created.title, created.id
    );
    Ok(created)
}

/// The agent named `name`, or the list of those that exist on stderr.
fn find_agent<'a>(agents: &'a [api::Agent], name: &str) -> Option<&'a api::Agent> {
    let found = client::agent_named(agents, name);
    if found.is_none() {
        eprintln!("Agent '{}' not found. Available:", name);
        for a in agents {
            eprintln!("  - {}", a.name);
        }
    }
    found
}

/// Print what alexd answered when it refused, and carry on with exit 0.
///
/// Exit 0 is how these subcommands have always reported a refusal; only a
/// transport failure, where alexd said nothing at all, is an error.
fn refused(e: anyhow::Error, prefix: &str) -> anyhow::Result<()> {
    match e.downcast_ref::<HttpError>() {
        Some(refusal) => {
            eprintln!("{prefix}{}", refusal.body);
            Ok(())
        }
        None => Err(e),
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let client = Client::from_env();

    match cli.command {
        Commands::Status => {
            let res = client.status_text().await?;
            println!("alexd status: {res}");
        }
        Commands::Chat {
            conversation,
            content,
        } => {
            let conversation_id = match conversation {
                Some(name) => Some(resolve_conversation(&client, Some(&name)).await?.id),
                None => None,
            };

            let request = api::ChatRequest {
                content: content.join(" "),
                conversation_id,
                timeout_secs: None,
                cancel_on_disconnect: false,
            };
            let answer = match client.chat(&request).await {
                Ok(answer) => answer,
                Err(e) => return refused(e, "Error from alexd: "),
            };
            match answer {
                // A shell command: print the console block as it came.
                api::ChatAnswer::Shell(shell) => {
                    println!("{}", shell.transcript.trim());
                    // The command's own status, so `alex chat '!...'` can be
                    // tested in a script the way any other command is. A turn
                    // has no exit code and keeps returning 0.
                    if shell.exit_code != 0 {
                        std::process::exit(shell.exit_code);
                    }
                }
                api::ChatAnswer::Reply(chat) => println!("{}", chat.reply.trim()),
            }
        }
        Commands::History {
            limit,
            conversation,
        } => {
            let conversation_id = match conversation {
                Some(name) => Some(resolve_conversation(&client, Some(&name)).await?.id),
                None => None,
            };

            let messages = match client.history(conversation_id, limit).await {
                Ok(messages) => messages,
                Err(e) => return refused(e, "Erreur: "),
            };

            println!();
            println!(
                "=== Historique des {} derniers messages ===",
                messages.len()
            );
            for msg in messages.iter().rev() {
                println!();
                println!("[{}] ({})", msg.role, msg.created_at);
                println!("{}", msg.content);
            }
            println!();
        }
        Commands::Gpu { command } => match command {
            GpuCommands::List => {
                let endpoints = match client.ollama_endpoints().await {
                    Ok(endpoints) => endpoints,
                    Err(e) => return refused(e, "Error: "),
                };
                for gpu in endpoints {
                    println!(
                        "{}\t{}\t{}",
                        gpu["name"].as_str().unwrap_or("?"),
                        if gpu["enabled"].as_bool().unwrap_or(true) {
                            "enabled"
                        } else {
                            "disabled"
                        },
                        gpu["url"].as_str().unwrap_or("?")
                    );
                }
            }
            GpuCommands::Enable { name } => {
                if let Err(e) = client.set_ollama_endpoint_enabled(&name, true).await {
                    return refused(e, "Error: ");
                }
                println!("GPU '{}' enabled", name);
            }
            GpuCommands::Disable { name } => {
                if let Err(e) = client.set_ollama_endpoint_enabled(&name, false).await {
                    return refused(e, "Error: ");
                }
                println!("GPU '{}' disabled", name);
            }
        },
        Commands::Agent { command } => match command {
            AgentCommands::List => {
                let agents = client.list_agents().await?;

                if agents.is_empty() {
                    println!("No agents found.");
                    return Ok(());
                }

                // One block per agent rather than a table: a persona runs to
                // hundreds of characters and a truncated one is exactly what
                // you cannot review. No IMAGE either — the container belongs
                // to the conversation — and TOOLS takes its place, because
                // what an agent can do is what makes it a kind.
                for (i, a) in agents.iter().enumerate() {
                    if i > 0 {
                        println!();
                    }
                    let model = if a.model.is_empty() {
                        "-".to_string()
                    } else {
                        a.model.join(", ")
                    };
                    println!(
                        "[{}] {}  ({})  [{}]",
                        a.id,
                        a.name,
                        model,
                        if a.enabled { "enabled" } else { "disabled" }
                    );
                    println!(
                        "    tools    {}",
                        if a.tools.is_empty() {
                            "-".to_string()
                        } else {
                            a.tools.join(", ")
                        }
                    );
                    println!("    power    {}", a.power_mode);
                    println!(
                        "    summary  {}",
                        if a.summary.trim().is_empty() {
                            "-"
                        } else {
                            a.summary.trim()
                        }
                    );
                    if a.prompt.trim().is_empty() {
                        println!("    prompt   -");
                    } else {
                        println!("    prompt");
                        for line in a.prompt.trim().lines() {
                            println!("      {line}");
                        }
                    }
                }
            }
            AgentCommands::Enable {
                agent_name,
                conversation,
            } => {
                let agents = client.list_agents().await?;
                let Some(agent) = find_agent(&agents, &agent_name) else {
                    return Ok(());
                };

                // Without -c, `agent enable NAME` controls global routing.
                // Keep the older conversation-specific form available when a
                // conversation is explicitly supplied.
                if conversation.is_none() {
                    let enable = api::UpdateAgentRequest {
                        enabled: Some(true),
                        ..Default::default()
                    };
                    if let Err(e) = client.update_agent(agent.id, &enable).await {
                        return refused(e, "Error: ");
                    }
                    println!("Agent '{}' enabled", agent.name);
                    return Ok(());
                }

                let conv = resolve_conversation(&client, conversation.as_deref()).await?;
                let update = api::UpdateConversationRequest {
                    agent_id: Some(agent.id),
                    task_id: None,
                };
                if let Err(e) = client.update_conversation(conv.id, &update).await {
                    return refused(e, "Error: ");
                }

                println!(
                    "Agent '{}' enabled on conversation '{}'",
                    agent.name, conv.title
                );
            }
            AgentCommands::Disable { agent_name } => {
                let agents = client.list_agents().await?;
                let Some(agent) = find_agent(&agents, &agent_name) else {
                    return Ok(());
                };
                let disable = api::UpdateAgentRequest {
                    enabled: Some(false),
                    ..Default::default()
                };
                if let Err(e) = client.update_agent(agent.id, &disable).await {
                    return refused(e, "Error: ");
                }
                println!("Agent '{}' disabled", agent.name);
            }
            AgentCommands::Update {
                agent_name,
                model,
                power_mode,
            } => {
                let agents = client.list_agents().await?;
                let Some(agent) = find_agent(&agents, &agent_name) else {
                    return Ok(());
                };

                let update = api::UpdateAgentRequest {
                    model: model.map(api::ListOrCsv::Csv),
                    power_mode,
                    ..Default::default()
                };
                let updated = match client.update_agent(agent.id, &update).await {
                    Ok(updated) => updated,
                    Err(e) => return refused(e, "Error: "),
                };
                let model_display = updated.model.first().map(String::as_str).unwrap_or("-");
                println!(
                    "Agent '{}' updated: model={}, power_mode={}",
                    updated.name, model_display, updated.power_mode
                );
            }
            AgentCommands::Start { conversation } => {
                let conv = resolve_conversation(&client, conversation.as_deref()).await?;
                if let Err(e) = client.agent_start(conv.id).await {
                    return refused(e, "Error: ");
                }
                println!("Agent container started for conversation '{}'", conv.title);
            }
            AgentCommands::Participants {
                agent_names,
                conversation,
            } => {
                let agents = client.list_agents().await?;

                // Resolve every name before sending: a list half-applied would
                // leave a conversation nobody asked for.
                let mut agent_ids = Vec::new();
                for name in &agent_names {
                    let Some(agent) = find_agent(&agents, name) else {
                        return Ok(());
                    };
                    agent_ids.push(agent.id);
                }

                let conv = resolve_conversation(&client, conversation.as_deref()).await?;

                if let Err(e) = client.set_conversation_agents(conv.id, &agent_ids).await {
                    return refused(e, "Error: ");
                }

                if agent_names.is_empty() {
                    println!("Conversation '{}' has no agent left", conv.title);
                } else {
                    println!("Conversation '{}': {}", conv.title, agent_names.join(", "));
                }
            }
        },
        Commands::Attach { conversation } => {
            let conversation_id = match conversation {
                Some(name) => Some(resolve_conversation(&client, Some(&name)).await?.id),
                None => None,
            };

            println!("docker exec alex-agent-{}", conversation_id.unwrap());
        }
        Commands::Task { command } => {
            // One shape for every action: the daemon takes the tool's own
            // arguments, so the CLI only has to name which conversation and
            // hand the object over.
            let (conversation, body) = match command {
                TaskCommands::List { conversation } => {
                    (conversation, serde_json::json!({"action": "list"}))
                }
                TaskCommands::Add {
                    title,
                    conversation,
                    check,
                    expected_output,
                    assign_to,
                    after,
                } => {
                    let mut body = serde_json::json!({
                        "action": "add",
                        "title": title.join(" "),
                    });
                    // Absent rather than null: the executor refuses a `check`
                    // it cannot parse, and a null is not a parse failure to
                    // explain to anybody.
                    if let Some(check) = check {
                        body["check"] = serde_json::json!(check);
                    }
                    if let Some(expected) = expected_output {
                        body["expected_output"] = serde_json::json!(expected);
                    }
                    if let Some(agent) = assign_to {
                        body["assign_to"] = serde_json::json!(agent);
                    }
                    if !after.is_empty() {
                        body["after"] = serde_json::json!(after);
                    }
                    (conversation, body)
                }
                TaskCommands::Assign {
                    id,
                    agent,
                    conversation,
                } => (
                    conversation,
                    serde_json::json!({"action": "assign", "id": id, "assign_to": agent}),
                ),
                TaskCommands::Done { id, conversation } => (
                    conversation,
                    serde_json::json!({"action": "done", "id": id}),
                ),
                TaskCommands::Drop { id, conversation } => (
                    conversation,
                    serde_json::json!({"action": "drop", "id": id}),
                ),
            };

            let conv = resolve_conversation(&client, conversation.as_deref()).await?;
            let answer = match client.conversation_task(conv.id, &body).await {
                Ok(answer) => answer,
                Err(e) => {
                    let Some(refusal) = e.downcast_ref::<HttpError>() else {
                        return Err(e);
                    };
                    let message = refusal.message();
                    eprintln!(
                        "{}",
                        if message.is_empty() {
                            "alexd refused the task"
                        } else {
                            &message
                        }
                    );
                    std::process::exit(1);
                }
            };
            println!("{}", answer["output"].as_str().unwrap_or_default().trim());
            // Said, because it is the difference between a row and an agent
            // actually starting on it.
            if answer["woke"].as_bool() == Some(true) {
                eprintln!(
                    "# the assignee was woken; `alex history -c {}` to read it",
                    conv.title
                );
            }
        }
        Commands::Infer {
            model,
            system,
            max_tokens,
            think,
            prompt,
        } => {
            let request = api::InferRequest {
                prompt: prompt.join(" "),
                model,
                system,
                max_tokens,
                think: think.then_some(true),
            };

            // Sortie non nulle sur erreur : cette commande est faite pour être
            // appelée par un script, qui doit pouvoir la tester sans lire sa
            // sortie.
            let answer = match client.infer(&request).await {
                Ok(answer) => answer,
                Err(e) => {
                    let Some(refusal) = e.downcast_ref::<HttpError>() else {
                        return Err(e);
                    };
                    // Some failures carry no body — a 404 from the router when
                    // the daemon predates this endpoint, for instance. Printing
                    // nothing would leave a script author with only an exit
                    // code.
                    if refusal.body.trim().is_empty() {
                        eprintln!("alexd a répondu {} (corps vide)", refusal.status);
                    } else {
                        eprintln!("{}", refusal.body);
                    }
                    std::process::exit(if refusal.status.is_client_error() {
                        2
                    } else {
                        1
                    });
                }
            };

            // Seule la réponse va sur stdout : le reste est du diagnostic et
            // irait polluer ce qu'un appelant capture.
            println!("{}", answer.response.trim());
            eprintln!(
                "[{} · {} ms · {} -> {} tokens]",
                answer.model, answer.elapsed_ms, answer.prompt_tokens, answer.completion_tokens,
            );
        }
        Commands::Tui => {
            tui::run().await?;
        }
    }

    Ok(())
}
