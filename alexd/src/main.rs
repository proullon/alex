use axum_server::Handle;
use std::net::SocketAddr;
use std::sync::{Arc, RwLock};
use std::time::Duration;
use std::{env, fs};
use tokio::signal;
use tracing::{Level, error, info, warn};

use alexd::{AppState, Auth, DEFAULT_TOKEN_PATH, Engine, build_router_with_auth};
use container::AgentManager;
use llm::OllamaManager;
use store::Database;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt().with_max_level(Level::INFO).init();

    // Every series exists from boot, empty rather than absent. A dashboard
    // querying a series nobody has touched yet shows "No data", which reads
    // exactly like a broken exporter.
    // Only the unlabelled ones can be materialised this way; a HistogramVec
    // emits nothing until it has a child, and a child needs label values that
    // would be fiction. See `llm::metrics::register`.
    llm::metrics::register();

    let db_path = env::var("ALEXD_DB").unwrap_or_else(|_| "data.db".to_string());
    let port: u16 = env::var("ALEXD_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);

    // Connexion à SQLite
    let db = Database::init(&db_path)
        .await
        .expect("Failed to init database");

    // Read OpenAI API key (optional — only needed for openai backend)
    let api_key_path = "/var/lib/alex/key";
    let api_key = fs::read_to_string(api_key_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    if api_key.is_none() {
        info!("No OpenAI API key found at {api_key_path}, openai backend disabled");
    }

    // Restore the persisted step budget, so a value set through the API
    // survives a restart. ALEXD_MAX_LLM_STEPS still wins, as an escape hatch
    // when a stored value has made the daemon unusable.
    match env::var("ALEXD_MAX_LLM_STEPS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
    {
        Some(v) => {
            engine::set_max_llm_steps(v);
            info!(max_llm_steps = v, "step budget from ALEXD_MAX_LLM_STEPS");
        }
        None => {
            if let Ok(Some(stored)) = db.get_preference(engine::PREF_MAX_LLM_STEPS).await
                && let Ok(v) = stored.parse::<usize>()
            {
                engine::set_max_llm_steps(v);
                info!(max_llm_steps = v, "step budget restored from preferences");
            }
        }
    }

    // Same arrangement for the multi-agent round budget.
    match env::var("ALEXD_MAX_AGENT_ROUNDS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
    {
        Some(v) => {
            engine::set_max_agent_rounds(v);
            info!(
                max_agent_rounds = v,
                "round budget from ALEXD_MAX_AGENT_ROUNDS"
            );
        }
        None => {
            if let Ok(Some(stored)) = db.get_preference(engine::PREF_MAX_AGENT_ROUNDS).await
                && let Ok(v) = stored.parse::<usize>()
            {
                engine::set_max_agent_rounds(v);
                info!(
                    max_agent_rounds = v,
                    "round budget restored from preferences"
                );
            }
        }
    }

    // Same arrangement for the coding agent's context cap: the env var is the
    // escape hatch, the preference is what an API call left behind.
    match env::var("ALEXD_CODING_AGENT_MAX_CTX")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|v| *v >= llm::MIN_CODING_AGENT_MAX_CTX)
    {
        Some(v) => {
            llm::set_coding_agent_max_ctx(v);
            info!(
                coding_agent_max_ctx = v,
                "context cap from ALEXD_CODING_AGENT_MAX_CTX"
            );
        }
        None => {
            if let Ok(Some(stored)) = db.get_preference(engine::PREF_CODING_AGENT_MAX_CTX).await
                && let Ok(v) = stored.parse::<u32>()
            {
                llm::set_coding_agent_max_ctx(v);
                info!(
                    coding_agent_max_ctx = v,
                    "context cap restored from preferences"
                );
            }
        }
    }

    // The credential agents present to continuity. Loaded here rather than in
    // docker::start so a misconfigured token file surfaces at boot instead of
    // as a 401 discovered later from an agent transcript.
    //
    // Not fatal, unlike the daemon's own token above. That one fails closed
    // because an unreadable file would otherwise serve every endpoint
    // unauthenticated — a security hole. This one has no such consequence: a
    // misfiled continuity token costs the agents their task tracker, and
    // taking chat and history down with it would be the larger outage. So it
    // is an error in the log and a warning per container, not an exit.
    let continuity_token = match continuity::load() {
        Ok(t) => t,
        Err(e) => {
            error!("continuity credential unusable, agents will run without one: {e}");
            None
        }
    };
    if continuity_token.is_some() {
        info!("continuity credential loaded: agents will act as the 'alex' account");
    } else {
        warn!(
            "no continuity credential — agents can reach continuity but every call will \
             be rejected. Write the 'alex' account token to {} (chown alex:alex, chmod \
             600) or set CONTINUITY_TOKEN.",
            continuity::DEFAULT_TOKEN_PATH
        );
    }

    // Initialize agent manager and recover existing containers
    let agent = AgentManager::new(continuity_token);
    if let Err(e) = agent.recover().await {
        warn!("Failed to recover agent containers: {e}");
    }

    let skip_synthesis = env::var("ALEXD_SKIP_SYNTHESIS")
        .map(|v| v == "1" || v == "true")
        .unwrap_or(false);
    if skip_synthesis {
        info!("ALEXD_SKIP_SYNTHESIS=1: synthesis call disabled");
    }

    // Infrastructure monitoring: load the inventory and start the background
    // poller that keeps the shared status snapshot fresh.
    let infra_path =
        env::var("ALEXD_INFRA").unwrap_or_else(|_| tools::infra::DEFAULT_INFRA_PATH.to_string());
    let infra_config = tools::infra::load_config(&infra_path);
    let ollama = OllamaManager::default().with_endpoints(infra_config.ollama_endpoints.clone());
    if !infra_config.ollama_endpoints.is_empty() {
        info!(
            count = infra_config.ollama_endpoints.len(),
            "configured Ollama worker pool"
        );
        ollama.start_pool_monitor();
        // Five minutes: the ladder follows the fleet, and the fleet changes
        // when a worker drops or is disabled. Faster would re-derive it for
        // nothing; slower would leave compaction aiming at a rung no worker
        // can hold for most of an outage.
        ollama.track_fleet_tiers(engine::DEFAULT_MODEL, std::time::Duration::from_secs(300));
    }
    let infra_snapshot = Arc::new(RwLock::new(tools::infra::InfraSnapshot::default()));
    // Bearer token. Absent means unauthenticated, which is only defensible on
    // a trusted LAN — /history exposes every conversation and POST /chat can
    // burn the OpenAI key — so say so loudly rather than starting quietly.
    let auth = match Auth::load(DEFAULT_TOKEN_PATH) {
        Ok(a) => a,
        Err(e) => {
            // Refuse to start rather than serve everything unauthenticated
            // after someone explicitly configured a token.
            error!("cannot load authentication token: {e}");
            std::process::exit(1);
        }
    };
    if auth.is_enabled() {
        info!("authentication enabled: bearer token required on all endpoints");
    } else {
        warn!(
            "alexd is UNAUTHENTICATED — every endpoint is open to anyone who can reach \
             this port. Set ALEXD_TOKEN or write a token to {DEFAULT_TOKEN_PATH} before \
             exposing it beyond a trusted LAN."
        );
    }

    // Let the self-check authenticate: without it the daemon probes itself,
    // gets 401, still reads as "up", and logs a rejected-request warning every
    // minute — 1400 a day of noise over the line meant to surface real
    // unauthorised access.
    let self_auth = auth
        .token()
        .map(|t| tools::infra::SelfAuth::new(t.to_string(), port));
    tools::infra::install(infra_snapshot.clone());
    tools::infra::spawn_poller(infra_config, infra_snapshot.clone(), self_auth);

    llm::install_current(ollama.clone());
    let state = AppState {
        engine: Engine::new(api_key, ollama, agent.clone(), db, skip_synthesis),
        infra: infra_snapshot,
        started_at: std::time::Instant::now(),
    };
    // Clone for the drain loop: `state` is moved into the router.
    let drain_state = state.clone();
    let app = build_router_with_auth(state, auth);

    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    let handle = Handle::new();
    let server = axum_server::bind(addr)
        .handle(handle.clone())
        // with_connect_info so the auth middleware can name the peer that got
        // rejected.
        .serve(app.into_make_service_with_connect_info::<SocketAddr>());

    info!("alexd running on {}", addr);

    // Pour un arrêt propre sur SIGTERM
    #[cfg(unix)]
    let shutdown_signal = async {
        use tokio::signal::unix::{SignalKind, signal};
        let mut term = signal(SignalKind::terminate()).expect("failed to install SIGTERM handler");
        tokio::select! {
            _ = signal::ctrl_c() => info!("Received SIGINT"),
            _ = term.recv() => info!("Received SIGTERM"),
        }
    };

    // Combien de temps on laisse aux tours en cours avant de couper.
    //
    // Un tour n'est pas une requête qui rend la main en millisecondes : c'est
    // plusieurs minutes d'inférence et une poignée d'appels d'outils. Le couper
    // laisse un fichier à moitié écrit et une conversation dont le dernier
    // message promet un travail qui n'a pas eu lieu.
    //
    // `TimeoutStopSec` dans l'unit doit rester AU-DESSUS de cette valeur, sinon
    // systemd envoie SIGKILL pendant qu'on attend et le drain ne sert à rien.
    let drain_secs: u64 = env::var("ALEXD_DRAIN_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);

    tokio::select! {
        _ = server => {},
        () = shutdown_signal => {
            engine::begin_drain(&drain_state.engine);
            let deadline = std::time::Instant::now() + Duration::from_secs(drain_secs);
            let mut in_flight = engine::turns_in_flight(&drain_state.engine);
            if in_flight > 0 {
                // Asked to stop, not left to finish. Waiting passively meant a
                // turn that had just started its plan ran its full budget
                // while systemd counted down; cancellation is cooperative, so
                // each loop still finishes the inference it is in and reports
                // the work it did before returning.
                let asked = engine::cancel_all_turns(&drain_state.engine, "shutdown").await;
                info!(
                    in_flight,
                    asked,
                    drain_secs,
                    "draining: asking the running turns to stop, refusing new ones"
                );
            }
            // Un second signal coupe tout de suite : quand on arrête deux fois,
            // c'est qu'on ne veut plus attendre.
            let forced = async {
                #[cfg(unix)]
                {
                    use tokio::signal::unix::{SignalKind, signal};
                    let mut term = signal(SignalKind::terminate())
                        .expect("failed to install SIGTERM handler");
                    tokio::select! {
                        _ = signal::ctrl_c() => {},
                        _ = term.recv() => {},
                    }
                }
                #[cfg(not(unix))]
                let _ = signal::ctrl_c().await;
            };
            tokio::pin!(forced);

            while in_flight > 0 && std::time::Instant::now() < deadline {
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(500)) => {}
                    _ = &mut forced => {
                        warn!(in_flight, "second signal: cutting the running turns");
                        break;
                    }
                }
                let now = engine::turns_in_flight(&drain_state.engine);
                if now != in_flight {
                    info!(in_flight = now, "draining: a turn finished");
                }
                in_flight = now;
            }
            if in_flight > 0 {
                warn!(
                    in_flight,
                    "drain deadline reached, cutting what is still running"
                );
            } else {
                info!("drained: no turn left running");
            }

            // Dans cet ordre, et pas l'inverse : arrêter les conteneurs avant
            // la fin des tours tuerait le travail qu'on vient d'attendre.
            info!("Shutting down alexd...");
            agent.stop_all().await;
            handle.graceful_shutdown(Some(Duration::from_secs(10)));
        }
    }

    info!("alexd stopped cleanly");
}
