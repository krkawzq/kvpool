//! Bridge from the Rust `tracing` events of the SDK and the transfer
//! engine to Python `logging`.
//!
//! Events are formatted where they happen and queued; one forwarder thread
//! hands them to `logging.getLogger(<prefix>.<crate>.<module>).log(...)`
//! with the GIL attached. The emitting thread never waits for the GIL, so
//! an event raised while an SDK lock is held cannot deadlock against a
//! Python thread that holds the GIL and waits for that lock. A full queue
//! drops records; the forwarder reports how many with the next one.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crossbeam_channel::{Receiver, Sender, TrySendError};
use parking_lot::Mutex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
use tracing_subscriber::{reload, EnvFilter, Registry};

/// Records waiting for the forwarder.
const QUEUE: usize = 4096;
/// Loggers kept resolved; beyond that the cache starts over.
const LOGGER_CACHE: usize = 256;

struct Record {
    level: Level,
    target: String,
    message: String,
}

struct Bridge {
    tx: Mutex<Sender<Record>>,
    /// Process that runs the forwarder: a forked child has none and gets
    /// its own on its next `init_logging`.
    pid: Mutex<u32>,
    prefix: Mutex<String>,
    dropped: AtomicU64,
    filter: reload::Handle<EnvFilter, Registry>,
}

static BRIDGE: OnceLock<Bridge> = OnceLock::new();

/// Python logging level of a tracing level.
fn py_level(level: Level) -> u32 {
    match level {
        Level::ERROR => 40,
        Level::WARN => 30,
        Level::INFO => 20,
        Level::DEBUG => 10,
        Level::TRACE => 5,
    }
}

/// `level` as an `EnvFilter` directive: Python level names map to their
/// tracing counterpart, anything else is taken as a directive.
fn directive(level: &str) -> String {
    match level.trim().to_ascii_lowercase().as_str() {
        "critical" | "fatal" | "error" => "error".into(),
        "warning" | "warn" => "warn".into(),
        "info" => "info".into(),
        "debug" => "debug".into(),
        "notset" | "trace" => "trace".into(),
        _ => level.trim().to_string(),
    }
}

/// Python logger name of an event target: `kvpool_sdk::session` under
/// prefix `kvpool` is `kvpool.sdk.session`.
fn logger_name(prefix: &str, target: &str) -> String {
    let rest = target.strip_prefix("kvpool_").unwrap_or(target).replace("::", ".");
    if prefix.is_empty() {
        rest
    } else {
        format!("{prefix}.{rest}")
    }
}

#[derive(Default)]
struct Fields {
    message: String,
    rest: String,
}

impl Visit for Fields {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.push_str(value);
        } else {
            let _ = write!(self.rest, " {}={}", field.name(), value);
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            let _ = write!(self.message, "{value:?}");
        } else {
            let _ = write!(self.rest, " {}={:?}", field.name(), value);
        }
    }
}

struct PyLogLayer;

impl<S: Subscriber> Layer<S> for PyLogLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let Some(b) = BRIDGE.get() else { return };
        let mut f = Fields::default();
        event.record(&mut f);
        f.message.push_str(&f.rest);
        let meta = event.metadata();
        let rec = Record { level: *meta.level(), target: meta.target().to_string(), message: f.message };
        if let Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) = b.tx.lock().try_send(rec) {
            b.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn forward(rx: Receiver<Record>) {
    let mut loggers: HashMap<String, Py<PyAny>> = HashMap::new();
    while let Ok(rec) = rx.recv() {
        let Some(b) = BRIDGE.get() else { return };
        let prefix = b.prefix.lock().clone();
        let dropped = b.dropped.swap(0, Ordering::Relaxed);
        let mut batch = vec![rec];
        batch.extend(rx.try_iter().take(QUEUE));
        // `None` once the interpreter is shutting down: nothing to log to.
        let attached = Python::try_attach(|py| {
            let Ok(logging) = py.import("logging") else { return };
            let mut log = |name: String, level: u32, msg: &str| {
                if loggers.len() >= LOGGER_CACHE {
                    loggers.clear();
                }
                let logger = match loggers.get(&name) {
                    Some(l) => l.bind(py).clone(),
                    None => match logging.call_method1("getLogger", (name.as_str(),)) {
                        Ok(l) => {
                            loggers.insert(name, l.clone().unbind());
                            l
                        }
                        Err(_) => return,
                    },
                };
                // A failing handler must not stop the bridge.
                let _ = logger.call_method1("log", (level, msg));
            };
            if dropped > 0 {
                log(logger_name(&prefix, "kvpool_py::logging"), 30, &format!("kvpool: {dropped} log records dropped (queue full)"));
            }
            for r in batch {
                log(logger_name(&prefix, &r.target), py_level(r.level), &r.message);
            }
        });
        if attached.is_none() {
            return;
        }
    }
}

fn start_forwarder() -> PyResult<Sender<Record>> {
    let (tx, rx) = crossbeam_channel::bounded(QUEUE);
    std::thread::Builder::new()
        .name("kvpool-log".into())
        .spawn(move || forward(rx))
        .map_err(|e| PyValueError::new_err(format!("cannot start the kvpool log thread: {e}")))?;
    Ok(tx)
}

/// Forwards SDK log events to the Python loggers under `logger`, at
/// `level` (a tracing `EnvFilter` directive such as `info` or
/// `kvpool_sdk::session=debug`, or a Python level name); without `level`,
/// the `KVPOOL_LOG` environment variable, else `info`. Calling it again
/// changes the prefix and the level. Returns whether this call installed
/// the bridge.
#[pyfunction]
#[pyo3(signature = (logger = "kvpool", level = None))]
pub fn init_logging(logger: &str, level: Option<&str>) -> PyResult<bool> {
    let spec = match level {
        Some(l) => directive(l),
        None => std::env::var("KVPOOL_LOG").ok().filter(|s| !s.trim().is_empty()).map_or_else(|| "info".to_string(), |s| directive(&s)),
    };
    let filter = EnvFilter::try_new(&spec).map_err(|e| PyValueError::new_err(format!("invalid kvpool log level {spec:?}: {e}")))?;
    let pid = std::process::id();
    if let Some(b) = BRIDGE.get() {
        *b.prefix.lock() = logger.to_string();
        b.filter.reload(filter).map_err(|e| PyValueError::new_err(format!("cannot change the kvpool log level: {e}")))?;
        let mut owner = b.pid.lock();
        if *owner != pid {
            *b.tx.lock() = start_forwarder()?;
            *owner = pid;
        }
        return Ok(false);
    }
    let (filter, handle) = reload::Layer::new(filter);
    let tx = start_forwarder()?;
    let mut installed = false;
    BRIDGE.get_or_init(|| {
        installed = true;
        Bridge { tx: Mutex::new(tx), pid: Mutex::new(pid), prefix: Mutex::new(logger.to_string()), dropped: AtomicU64::new(0), filter: handle }
    });
    if !installed {
        // Another thread installed it meanwhile; apply this call's settings.
        return init_logging(logger, level);
    }
    let subscriber = Registry::default().with(filter).with(PyLogLayer);
    tracing::subscriber::set_global_default(subscriber).map_err(|e| PyValueError::new_err(format!("cannot install the kvpool log bridge: {e}")))?;
    Ok(true)
}

