//! Infrastructure monitoring.
//!
//! A background poller probes the hosts and services declared in a TOML
//! inventory (`/var/lib/alex/infra.toml` by default), keeps a live snapshot in
//! shared state, and renders it into the assistant's context so Alex always
//! knows the current state of the user's physical and service infrastructure.
//!
//! Checks are cheap and non-invasive:
//! - hosts: ICMP `ping` and/or TCP port connects (`tcp:22`, `ssh`, `http`, ...)
//! - services: an HTTP GET against a health URL (status code + latency)

use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::net::TcpStream;
use tokio::process::Command;
use tracing::{info, warn};

/// Default path to the inventory file.
pub const DEFAULT_INFRA_PATH: &str = "/var/lib/alex/infra.toml";
/// Per-probe timeout.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
/// How often the background poller refreshes the snapshot.
pub const POLL_INTERVAL: Duration = Duration::from_secs(60);

/// Shared, atomically-swappable snapshot handle stored in `AppState`.
pub type SharedSnapshot = Arc<RwLock<InfraSnapshot>>;

// ---------------------------------------------------------------------------
// Inventory (parsed from TOML)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
pub struct InfraConfig {
    #[serde(default, rename = "host")]
    pub hosts: Vec<HostSpec>,
    #[serde(default, rename = "service")]
    pub services: Vec<ServiceSpec>,
    /// Ollama workers used by the inference router.
    #[serde(default, rename = "ollama_endpoint")]
    pub ollama_endpoints: Vec<llm::OllamaEndpointConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HostSpec {
    pub name: String,
    pub addr: String,
    /// Reachability checks. Each is one of:
    /// `ping`, `tcp:<port>`, or a named alias (`ssh`, `http`, `https`).
    /// Defaults to `["ping"]` when omitted.
    #[serde(default)]
    pub checks: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServiceSpec {
    pub name: String,
    pub url: String,
}

/// Load the inventory, tolerating a missing or malformed file (returns an empty
/// inventory in both cases so the daemon still boots).
pub fn load_config(path: &str) -> InfraConfig {
    match std::fs::read_to_string(path) {
        Ok(s) => match toml::from_str::<InfraConfig>(&s) {
            Ok(cfg) => {
                info!(
                    path,
                    hosts = cfg.hosts.len(),
                    services = cfg.services.len(),
                    "loaded infra inventory"
                );
                cfg
            }
            Err(e) => {
                warn!(path, error = %e, "failed to parse infra inventory; monitoring disabled");
                InfraConfig::default()
            }
        },
        Err(_) => {
            info!(path, "no infra inventory found; monitoring disabled");
            InfraConfig::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Snapshot (probe results)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Up,
    Down,
    Unknown,
}

impl State {
    fn mark(self) -> &'static str {
        match self {
            State::Up => "UP",
            State::Down => "DOWN",
            State::Unknown => "??",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TargetStatus {
    pub name: String,
    /// `"host"` or `"service"`.
    pub kind: String,
    pub state: State,
    /// Human-readable detail, e.g. `"ping 2ms"`, `"http 200 15ms"`, `"timeout"`.
    pub detail: String,
    pub latency_ms: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct InfraSnapshot {
    /// Unix seconds of the last completed poll; `None` before the first poll.
    pub updated_at: Option<u64>,
    pub targets: Vec<TargetStatus>,
}

impl InfraSnapshot {
    pub fn up_down_counts(&self) -> (usize, usize) {
        let up = self.targets.iter().filter(|t| t.state == State::Up).count();
        let down = self
            .targets
            .iter()
            .filter(|t| t.state == State::Down)
            .count();
        (up, down)
    }

    /// Render a compact summary of the inventory.
    ///
    /// It was written to be injected into every system prompt, which is what
    /// it cost: a snapshot of the whole fleet in front of every turn, in every
    /// conversation, whether or not anyone had asked. That injection was
    /// removed in `f35d64c` and this comment went on describing it for
    /// months. It is now read on demand, by an agent that asked, through
    /// `infra_report`.
    ///
    /// `None` when there is no inventory at all, so the caller can say nothing
    /// rather than say "0 up, 0 down".
    pub fn render_summary(&self) -> Option<String> {
        if self.targets.is_empty() {
            return None;
        }
        let (up, down) = self.up_down_counts();
        let age = match self.updated_at {
            Some(ts) => match SystemTime::now().duration_since(UNIX_EPOCH) {
                Ok(now) => format!("{}s ago", now.as_secs().saturating_sub(ts)),
                Err(_) => "recently".to_string(),
            },
            None => "pending first poll".to_string(),
        };
        let mut out = format!("{up} up, {down} down (checked {age}):\n");
        for t in &self.targets {
            out.push_str(&format!(
                "- {} [{}] {} — {}\n",
                t.name,
                t.kind,
                t.state.mark(),
                t.detail
            ));
        }
        Some(out)
    }
}

fn now_secs() -> Option<u64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs())
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------

enum Check {
    Ping,
    Tcp(u16),
}

/// Parse a check spec into a concrete probe. Named aliases map to well-known
/// ports. Unrecognised specs fall back to a TCP connect on the parsed port, or
/// ping if no port can be determined.
fn parse_check(spec: &str) -> Check {
    let spec = spec.trim().to_lowercase();
    if spec == "ping" {
        return Check::Ping;
    }
    // alias or alias:port  (ssh, http, https, tcp:<port>)
    let (name, port_str) = spec.split_once(':').unwrap_or((spec.as_str(), ""));
    let default_port = match name {
        "ssh" => Some(22),
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    };
    if let Ok(p) = port_str.parse::<u16>() {
        Check::Tcp(p)
    } else if let Some(p) = default_port {
        Check::Tcp(p)
    } else {
        Check::Ping
    }
}

async fn probe_ping(addr: &str) -> (bool, String, Option<u64>) {
    let start = Instant::now();
    // Linux ping: -c1 one packet, -W2 two-second reply timeout.
    let fut = Command::new("ping")
        .args(["-c", "1", "-W", "2", addr])
        .output();
    match tokio::time::timeout(PROBE_TIMEOUT, fut).await {
        Ok(Ok(out)) if out.status.success() => {
            let ms = start.elapsed().as_millis() as u64;
            (true, format!("ping {ms}ms"), Some(ms))
        }
        Ok(Ok(_)) => (false, "ping unreachable".to_string(), None),
        Ok(Err(e)) => (false, format!("ping error: {e}"), None),
        Err(_) => (false, "ping timeout".to_string(), None),
    }
}

async fn probe_tcp(addr: &str, port: u16) -> (bool, String, Option<u64>) {
    let target = format!("{addr}:{port}");
    let start = Instant::now();
    match tokio::time::timeout(PROBE_TIMEOUT, TcpStream::connect(&target)).await {
        Ok(Ok(_)) => {
            let ms = start.elapsed().as_millis() as u64;
            (true, format!("tcp:{port} {ms}ms"), Some(ms))
        }
        Ok(Err(_)) => (false, format!("tcp:{port} refused"), None),
        Err(_) => (false, format!("tcp:{port} timeout"), None),
    }
}

async fn probe_host(host: &HostSpec) -> TargetStatus {
    let checks: Vec<String> = if host.checks.is_empty() {
        vec!["ping".to_string()]
    } else {
        host.checks.clone()
    };

    let mut all_ok = true;
    let mut details = Vec::new();
    let mut best_latency: Option<u64> = None;

    for spec in &checks {
        let (ok, detail, lat) = match parse_check(spec) {
            Check::Ping => probe_ping(&host.addr).await,
            Check::Tcp(p) => probe_tcp(&host.addr, p).await,
        };
        if !ok {
            all_ok = false;
        }
        if let Some(l) = lat {
            best_latency = Some(best_latency.map_or(l, |b| b.min(l)));
        }
        details.push(detail);
    }

    TargetStatus {
        name: host.name.clone(),
        kind: "host".to_string(),
        state: if all_ok { State::Up } else { State::Down },
        detail: details.join(", "),
        latency_ms: best_latency,
    }
}

/// Probe a service.
///
/// `self_auth` is sent **only** when the URL points at this daemon. Without it
/// the self-check gets a 401 once auth is enabled, which counts as "answered"
/// so the service still reads as up while verifying nothing — and it logs a
/// rejected-request warning every poll, drowning the log line that exists to
/// surface real unauthorised access.
///
/// The token is never attached to any other target: an inventory entry points
/// at third-party services, and handing them a credential would be worse than
/// the problem being solved.
async fn probe_service(
    client: &reqwest::Client,
    svc: &ServiceSpec,
    self_auth: Option<&SelfAuth>,
) -> TargetStatus {
    let start = Instant::now();
    let mut req = client.get(&svc.url).timeout(PROBE_TIMEOUT);
    if let Some(auth) = self_auth
        && auth.is_self(&svc.url)
    {
        req = req.bearer_auth(&auth.token);
    }
    let (state, detail, latency) = match req.send().await {
        Ok(resp) => {
            let ms = start.elapsed().as_millis() as u64;
            let code = resp.status().as_u16();
            // Treat any answered request (2xx/3xx/4xx) as "the service is up".
            // Only 5xx and transport errors count as down.
            if resp.status().is_server_error() {
                (State::Down, format!("http {code} {ms}ms"), Some(ms))
            } else {
                (State::Up, format!("http {code} {ms}ms"), Some(ms))
            }
        }
        Err(e) if e.is_timeout() => (State::Down, "http timeout".to_string(), None),
        Err(e) if e.is_connect() => (State::Down, "http unreachable".to_string(), None),
        Err(_) => (State::Down, "http error".to_string(), None),
    };
    TargetStatus {
        name: svc.name.clone(),
        kind: "service".to_string(),
        state,
        detail,
        latency_ms: latency,
    }
}

/// Probe every target in the inventory concurrently and return a fresh snapshot.
pub async fn probe_all(
    config: &InfraConfig,
    client: &reqwest::Client,
    self_auth: Option<&SelfAuth>,
) -> InfraSnapshot {
    let host_futs = config.hosts.iter().map(probe_host);
    let svc_futs = config
        .services
        .iter()
        .map(|s| probe_service(client, s, self_auth));

    let (hosts, services) = futures::future::join(
        futures::future::join_all(host_futs),
        futures::future::join_all(svc_futs),
    )
    .await;

    let mut targets = hosts;
    targets.extend(services);

    InfraSnapshot {
        updated_at: now_secs(),
        targets,
    }
}

// ---------------------------------------------------------------------------
// Background poller
// ---------------------------------------------------------------------------

/// Spawn the background poll loop. Fires immediately, then every
/// [`POLL_INTERVAL`]. Logs UP↔DOWN transitions and never blocks chat.
/// No-op (logs a message) when the inventory is empty.
/// The daemon's own base URLs and bearer token, so the self-check can
/// authenticate without the token ever reaching another host.
#[derive(Clone)]
pub struct SelfAuth {
    pub token: String,
    prefixes: Vec<String>,
}

impl SelfAuth {
    pub fn new(token: String, port: u16) -> Self {
        Self {
            token,
            prefixes: ["127.0.0.1", "localhost", "[::1]", "0.0.0.0"]
                .iter()
                .map(|h| format!("http://{h}:{port}"))
                .collect(),
        }
    }

    /// True when `url` addresses this daemon.
    ///
    /// The prefix must end at a path boundary: a bare `starts_with` would treat
    /// `http://127.0.0.1:80800` as this daemon on port 8080, and hand the token
    /// to whatever runs there.
    fn is_self(&self, url: &str) -> bool {
        self.prefixes.iter().any(|p| {
            url.strip_prefix(p.as_str())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
        })
    }
}

pub fn spawn_poller(config: InfraConfig, snapshot: SharedSnapshot, self_auth: Option<SelfAuth>) {
    if config.hosts.is_empty() && config.services.is_empty() {
        info!("infra inventory empty; poller not started");
        return;
    }
    tokio::spawn(async move {
        let client = reqwest::Client::new();
        let mut ticker = tokio::time::interval(POLL_INTERVAL);
        let mut prev: HashMap<String, State> = HashMap::new();
        loop {
            // `interval` fires the first tick immediately → probe at startup.
            ticker.tick().await;
            let snap = probe_all(&config, &client, self_auth.as_ref()).await;

            for t in &snap.targets {
                match prev.get(&t.name) {
                    Some(&old) if old != t.state => {
                        warn!(
                            target = %t.name,
                            from = old.mark(),
                            to = t.state.mark(),
                            detail = %t.detail,
                            "infra state transition"
                        );
                    }
                    _ => {}
                }
                prev.insert(t.name.clone(), t.state);
            }

            let (up, down) = snap.up_down_counts();
            info!(up, down, "infra poll complete");

            if let Ok(mut w) = snapshot.write() {
                *w = snap;
            }
        }
    });
}

/// The snapshot the daemon polls into, reachable without an `AppState`.
///
/// The agent loops do not carry one, and threading it through two loops for a
/// read-only tool would touch a dozen signatures for nothing. Same shape as
/// `vault::VaultConfig::load()`: the tool asks a module, not its caller.
static CURRENT: std::sync::OnceLock<SharedSnapshot> = std::sync::OnceLock::new();

/// Called once at startup, by the same code that spawns the poller.
pub fn install(snapshot: SharedSnapshot) {
    let _ = CURRENT.set(snapshot);
}

/// The latest poll, or `None` on a daemon with no inventory.
pub fn current() -> Option<InfraSnapshot> {
    CURRENT
        .get()
        .and_then(|s| s.read().ok().map(|guard| guard.clone()))
}

#[cfg(test)]
mod self_auth_tests {
    use super::SelfAuth;

    #[test]
    fn recognises_its_own_daemon() {
        let a = SelfAuth::new("t".into(), 8080);
        for u in [
            "http://127.0.0.1:8080/status",
            "http://localhost:8080/infra",
            "http://[::1]:8080/status",
            "http://0.0.0.0:8080/status",
        ] {
            assert!(a.is_self(u), "{u} should be self");
        }
    }

    #[test]
    fn never_matches_another_host_or_port() {
        // The token must not reach a third-party service in the inventory.
        let a = SelfAuth::new("t".into(), 8080);
        for u in [
            "http://server.lan:3000",         // gitea
            "http://127.0.0.1:8384",          // syncthing, same host other port
            "http://127.0.0.1:80800/status",  // port is a prefix of another
            "https://127.0.0.1:8080/status",  // https, not how we address ourselves
            "http://desktop.lan:8080/status", // by hostname, not loopback
        ] {
            assert!(!a.is_self(u), "{u} must not be treated as self");
        }
    }
}
