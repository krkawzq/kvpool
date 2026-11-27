//! CPU copy threads between the host pool and pinned staging.
//!
//! Each thread is pinned to the engine's CPU set (the pool's NUMA node by
//! default) and takes tasks from two queues, expedited first. A chunk's host
//! copy is split into a few tasks so all threads work on the same chunk and
//! it reaches the DMA stage as early as possible; the thread finishing the
//! last task of a chunk reports the chunk.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use crossbeam_channel::{select, Receiver, Sender};

use crate::memcpy::{self, CopyKind};
use crate::plan::Piece;

pub struct CopyTask {
    pub pieces: Vec<Piece>,
    /// Address of the chunk's staging data.
    pub staging: u64,
    /// Host -> staging (loads) or staging -> host (stores).
    pub to_staging: bool,
    pub chunk: usize,
    /// Tasks of the chunk not yet finished.
    pub remaining: Arc<AtomicUsize>,
}

pub type Notify = Arc<dyn Fn(usize) + Send + Sync>;

pub struct CopyPool {
    hi: Option<Sender<CopyTask>>,
    lo: Option<Sender<CopyTask>>,
    threads: Vec<JoinHandle<()>>,
    pub nthreads: usize,
}

impl CopyPool {
    /// `cpus[i]` is the CPU set of thread `i`.
    pub fn new(cpus: Vec<Vec<usize>>, kind: CopyKind, notify: Notify) -> std::io::Result<CopyPool> {
        let (hi_tx, hi_rx) = crossbeam_channel::unbounded();
        let (lo_tx, lo_rx) = crossbeam_channel::unbounded();
        let nthreads = cpus.len();
        let mut threads = Vec::new();
        for (i, set) in cpus.into_iter().enumerate() {
            let (hi, lo, notify) = (hi_rx.clone(), lo_rx.clone(), notify.clone());
            threads.push(std::thread::Builder::new().name(format!("kvpool-copy-{i}")).spawn(move || {
                // Unpinned threads still copy correctly, only slower.
                let _ = crate::numa::pin_thread(&set);
                worker(hi, lo, kind, notify)
            })?);
        }
        Ok(CopyPool { hi: Some(hi_tx), lo: Some(lo_tx), threads, nthreads })
    }

    pub fn submit(&self, task: CopyTask, expedited: bool) {
        let tx = if expedited { &self.hi } else { &self.lo };
        if let Some(tx) = tx {
            // The receivers live as long as the pool.
            let _ = tx.send(task);
        }
    }
}

impl Drop for CopyPool {
    fn drop(&mut self) {
        self.hi = None;
        self.lo = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn worker(hi: Receiver<CopyTask>, lo: Receiver<CopyTask>, kind: CopyKind, notify: Notify) {
    loop {
        let task = match hi.try_recv() {
            Ok(t) => t,
            Err(_) => select! {
                recv(hi) -> t => match t { Ok(t) => t, Err(_) => return },
                recv(lo) -> t => match t { Ok(t) => t, Err(_) => return },
            },
        };
        run(&task, kind);
        if task.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            notify(task.chunk);
        }
    }
}

fn run(task: &CopyTask, kind: CopyKind) {
    for p in &task.pieces {
        let stage = (task.staging + p.off) as *mut u8;
        let host = p.host as *mut u8;
        // SAFETY: the engine owns the staging chunk for the task's lifetime
        // and keeps the pool mapping alive while the job runs.
        unsafe {
            if task.to_staging {
                memcpy::copy(kind, stage, host, p.len as usize)
            } else {
                memcpy::copy(kind, host, stage, p.len as usize)
            }
        }
    }
    memcpy::fence();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn chunks_are_reported_once_all_tasks_finish() {
        let done = Arc::new(Mutex::new(Vec::new()));
        let d = done.clone();
        let (tx, rx) = crossbeam_channel::unbounded();
        let pool = CopyPool::new(vec![vec![]; 3], CopyKind::Nt, Arc::new(move |c| {
            d.lock().unwrap().push(c);
            tx.send(c).unwrap();
        }))
        .unwrap();
        let src: Vec<u8> = (0..100_000u32).map(|i| (i % 253) as u8).collect();
        let mut stage = vec![0u8; 100_000];
        let pieces = vec![Piece { host: src.as_ptr() as u64, off: 0, len: 60_000 }, Piece { host: src.as_ptr() as u64 + 60_000, off: 60_000, len: 40_000 }];
        let parts = crate::plan::split_pieces(&pieces, 3, 4096);
        let remaining = Arc::new(AtomicUsize::new(parts.len()));
        for (i, part) in parts.into_iter().enumerate() {
            pool.submit(CopyTask { pieces: part, staging: stage.as_mut_ptr() as u64, to_staging: true, chunk: 7, remaining: remaining.clone() }, i == 0);
        }
        assert_eq!(rx.recv().unwrap(), 7);
        assert_eq!(stage, src);
        drop(pool);
        assert_eq!(*done.lock().unwrap(), vec![7]);
    }
}
