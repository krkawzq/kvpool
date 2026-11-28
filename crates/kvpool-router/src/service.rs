//! The router process: one core thread owns the [`Router`] and handles
//! every event in arrival order (frontend requests, daemon frames, timers);
//! frontend connections, daemon links and the metrics endpoint run on their
//! own threads and talk to the core through one channel.

use std::collections::{HashMap, HashSet};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::{bounded, unbounded, Receiver, RecvTimeoutError, Sender};
use kvpool_core::{BlockKey, Schema};
use kvpool_proto::frame::Flags;
use kvpool_proto::hello::Limits;
use kvpool_proto::{FrontRequest, FrontResponse, WireError};
use tracing::info;

use crate::config::{Config, SchemaInfo};
use crate::daemons::{self, DaemonEvent, DaemonLink};
use crate::front::{self, WriterMsg};
use crate::placement::{Origin, Output, Router};
use crate::timers::Time;

pub enum Event {
    ConnOpen { conn: u64, writer: Sender<WriterMsg> },
    Front { conn: u64, req_id: u64, req: FrontRequest, keys: Option<Result<Vec<BlockKey>, WireError>> },
    ConnClosed { conn: u64 },
    Daemon(DaemonEvent),
    Metrics { reply: Sender<String> },
    Shutdown,
}

#[derive(Clone, Debug)]
pub struct ServiceConfig {
    pub router: Config,
    pub schemas: Vec<Schema>,
    /// (address to connect to, address peers use) per daemon.
    pub daemons: Vec<(String, String)>,
    pub unix: Option<PathBuf>,
    pub tcp: Option<String>,
    pub metrics: Option<String>,
    pub limits: Limits,
}

pub struct Service {
    pub unix_path: Option<PathBuf>,
    pub tcp_addr: Option<SocketAddr>,
    pub metrics_addr: Option<SocketAddr>,
    events: Sender<Event>,
    stop: Arc<AtomicBool>,
    core: Option<JoinHandle<()>>,
}

impl Service {
    pub fn start(cfg: ServiceConfig) -> Result<Service> {
        anyhow::ensure!(cfg.unix.is_some() || cfg.tcp.is_some(), "no frontend port configured");
        for s in &cfg.schemas {
            s.validate().map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        let (tx, rx) = unbounded::<Event>();
        let stop = Arc::new(AtomicBool::new(false));
        let infos = Arc::new(cfg.schemas.iter().cloned().map(SchemaInfo::new).collect::<Vec<_>>());
        let mut links = Vec::new();
        for (i, (addr, _)) in cfg.daemons.iter().enumerate() {
            links.push(daemons::spawn(i as u32, addr.clone(), cfg.router.name.clone(), tx.clone(), stop.clone())?);
        }
        let unix_path = match &cfg.unix {
            Some(p) => Some(front::spawn_unix(p.clone(), tx.clone(), infos.clone(), stop.clone())?),
            None => None,
        };
        let tcp_addr = match &cfg.tcp {
            Some(a) => Some(front::spawn_tcp(a, tx.clone(), infos.clone(), stop.clone())?),
            None => None,
        };
        let metrics_addr = match &cfg.metrics {
            Some(a) => {
                let l = TcpListener::bind(a)?;
                let local = l.local_addr()?;
                let (events, stop) = (tx.clone(), stop.clone());
                std::thread::Builder::new().name("metrics".into()).spawn(move || {
                    crate::metrics::serve_http(l, stop, || {
                        let (rtx, rrx) = bounded(1);
                        events.send(Event::Metrics { reply: rtx }).ok()?;
                        rrx.recv_timeout(Duration::from_secs(2)).ok()
                    })
                })?;
                info!(addr = %local, "metrics endpoint");
                Some(local)
            }
            None => None,
        };
        let core = {
            let (cfg, limits) = (cfg.clone(), cfg.limits);
            std::thread::Builder::new().name("core".into()).spawn(move || Core::new(cfg, links, limits).run(rx))?
        };
        Ok(Service { unix_path, tcp_addr, metrics_addr, events: tx, stop, core: Some(core) })
    }

    /// Blocks until the core stops.
    pub fn wait(mut self) {
        if let Some(c) = self.core.take() {
            let _ = c.join();
        }
    }

    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.events.send(Event::Shutdown);
        if let Some(c) = self.core.take() {
            let _ = c.join();
        }
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.events.send(Event::Shutdown);
    }
}

struct Conn {
    writer: Sender<WriterMsg>,
    /// Route requests without their final reply yet.
    routes: HashSet<u64>,
}

struct Core {
    router: Router,
    clock: Instant,
    conns: HashMap<u64, Conn>,
    links: Vec<DaemonLink>,
    /// Current connection number per daemon link.
    link_conn: Vec<u64>,
    limits: Limits,
}

impl Core {
    fn new(cfg: ServiceConfig, links: Vec<DaemonLink>, limits: Limits) -> Self {
        let clock = Instant::now();
        let n = links.len();
        Core { router: Router::new(cfg.router, cfg.schemas, cfg.daemons, 0), clock, conns: HashMap::new(), links, link_conn: vec![0; n], limits }
    }

    fn now(&self) -> Time {
        self.clock.elapsed().as_micros() as Time
    }

    fn run(mut self, rx: Receiver<Event>) {
        loop {
            let now = self.now();
            let wait = self.router.next_deadline().map_or(1_000_000, |d| d.saturating_sub(now)).min(1_000_000);
            match rx.recv_timeout(Duration::from_micros(wait)) {
                Ok(Event::Shutdown) | Err(RecvTimeoutError::Disconnected) => break,
                Ok(ev) => self.handle(ev),
                Err(RecvTimeoutError::Timeout) => {}
            }
            let now = self.now();
            if self.router.next_deadline().is_some_and(|d| d <= now) {
                self.router.tick(now);
            }
            self.dispatch();
        }
    }

    fn reply(&self, origin: Origin, msg: FrontResponse) {
        if let Some(c) = self.conns.get(&origin.conn) {
            let _ = c.writer.send(WriterMsg { flags: Flags::REPLY, req_id: origin.req_id, msg });
        }
    }

    fn handle(&mut self, ev: Event) {
        let now = self.now();
        match ev {
            Event::ConnOpen { conn, writer } => {
                self.conns.insert(conn, Conn { writer, routes: HashSet::new() });
            }
            Event::ConnClosed { conn } => {
                self.conns.remove(&conn);
                self.router.conn_closed(now, conn);
            }
            Event::Front { conn, req_id, req, keys } => {
                let origin = Origin { conn, req_id };
                match req {
                    FrontRequest::Hello(_) => {
                        let r = self.router.hello_reply(now, conn, self.limits);
                        self.reply(origin, FrontResponse::Hello(r));
                    }
                    FrontRequest::Route(rq) => {
                        let Some(c) = self.conns.get_mut(&conn) else { return };
                        if c.routes.contains(&req_id) {
                            self.reply(origin, FrontResponse::Error(WireError::bad_request("req_id already in use on this connection")));
                            return;
                        }
                        if c.routes.len() >= self.limits.max_inflight as usize {
                            self.reply(origin, FrontResponse::Error(WireError::Overloaded { retry_after_ms: 10 }));
                            return;
                        }
                        c.routes.insert(req_id);
                        let t0 = Instant::now();
                        self.router.route(now, origin, rq, keys);
                        self.router.observe_route_seconds(t0.elapsed().as_secs_f64());
                    }
                    FrontRequest::Lookup(rq) => {
                        let t0 = Instant::now();
                        let r = self.router.lookup(now, rq, keys);
                        self.router.observe_lookup_seconds(t0.elapsed().as_secs_f64());
                        self.reply(origin, r.map_or_else(FrontResponse::Error, FrontResponse::Lookup));
                    }
                    FrontRequest::Started { id } => self.router.started(now, Some(origin), &id),
                    FrontRequest::Finished { id, outcome } => self.router.finished(now, Some(origin), &id, outcome),
                    FrontRequest::Stats => {
                        let s = self.router.stats(now);
                        self.reply(origin, FrontResponse::Stats(s));
                    }
                    FrontRequest::Ping => self.reply(origin, FrontResponse::Pong),
                }
            }
            Event::Daemon(ev) => match ev {
                DaemonEvent::Up { node, conn, reply } => {
                    self.link_conn[node as usize] = conn;
                    self.router.daemon_up(now, node, &reply);
                }
                DaemonEvent::Down { node, conn } => {
                    if self.link_conn[node as usize] == conn {
                        self.router.daemon_down(now, node);
                    }
                }
                DaemonEvent::Frame { node, conn, resp } => {
                    if self.link_conn[node as usize] == conn {
                        self.router.daemon_frame(now, node, resp);
                    }
                }
                DaemonEvent::Reply { node, kind, resp } => self.router.daemon_reply(now, node, kind, resp),
            },
            Event::Metrics { reply } => {
                let _ = reply.send(self.router.exposition(now).text);
            }
            Event::Shutdown => {}
        }
    }

    fn dispatch(&mut self) {
        for o in self.router.take_output() {
            match o {
                Output::Front { origin, more, msg } => {
                    let Some(c) = self.conns.get_mut(&origin.conn) else { continue };
                    if !more {
                        c.routes.remove(&origin.req_id);
                    }
                    let flags = if more { Flags::REPLY | Flags::MORE } else { Flags::REPLY };
                    let _ = c.writer.send(WriterMsg { flags, req_id: origin.req_id, msg });
                }
                Output::Daemon { node, req } => {
                    let link = &self.links[node as usize];
                    let gather = matches!(req, kvpool_proto::DaemonRequest::Gather(_));
                    let sent = link.connected.load(Ordering::Relaxed) && link.tx.send(req).is_ok();
                    if !sent && gather {
                        self.router.gather_failed();
                    }
                }
            }
        }
    }
}
