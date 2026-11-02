//! Per-device I/O threads. Each thread owns one io_uring of the device's slot
//! file. Reads (promotions on a request's critical path) always go before
//! writes (background write-back).

use std::sync::Arc;

use crossbeam_channel::{select_biased, unbounded, Receiver, Sender};
use kvpool_core::slotfile::{SlotFile, SlotIo};

pub type Done = Box<dyn FnOnce(kvpool_core::Result<()>) + Send>;

pub struct Job {
    pub ios: Vec<SlotIo>,
    pub done: Done,
}

pub struct Device {
    pub file: Arc<SlotFile>,
    reads: Sender<Job>,
    writes: Sender<Job>,
}

impl Device {
    pub fn start(file: SlotFile, dev: usize) -> Device {
        let file = Arc::new(file);
        let (reads, read_rx) = unbounded::<Job>();
        let (writes, write_rx) = unbounded::<Job>();
        for ring in 0..file.rings() {
            let (f, r, w) = (file.clone(), read_rx.clone(), write_rx.clone());
            std::thread::Builder::new()
                .name(format!("io-d{dev}-r{ring}"))
                .spawn(move || serve(f, ring, r, w))
                .expect("spawn io thread");
        }
        Device { file, reads, writes }
    }

    /// Queues `ios` as one job for whichever ring is free next.
    pub fn submit_part(&self, ios: Vec<SlotIo>, write: bool, done: Done) {
        let tx = if write { &self.writes } else { &self.reads };
        tx.send(Job { ios, done }).expect("io threads are alive");
    }

    /// Splits `ios` into one job per ring so a large batch uses every ring,
    /// and calls `done` once with the first error, after all parts finish.
    pub fn submit(&self, ios: Vec<SlotIo>, write: bool, done: Done) {
        let per = ios.len().div_ceil(self.file.rings()).max(1);
        let mut chunks: Vec<Vec<SlotIo>> = ios.chunks(per).map(<[SlotIo]>::to_vec).collect();
        if chunks.is_empty() {
            chunks.push(Vec::new());
        }
        // Count the parts actually queued: fewer blocks than rings give fewer parts.
        let pending = Arc::new(parking_lot::Mutex::new((chunks.len(), Ok(()), Some(done))));
        for chunk in chunks {
            let p = pending.clone();
            let part_done: Done = Box::new(move |res| {
                let mut g = p.lock();
                if res.is_err() && g.1.is_ok() {
                    g.1 = res;
                }
                g.0 -= 1;
                if g.0 == 0 {
                    let res = std::mem::replace(&mut g.1, Ok(()));
                    let done = g.2.take().expect("done called once");
                    drop(g);
                    done(res);
                }
            });
            let job = Job { ios: chunk, done: part_done };
            let tx = if write { &self.writes } else { &self.reads };
            tx.send(job).expect("io threads are alive");
        }
    }
}

fn serve(file: Arc<SlotFile>, ring: usize, reads: Receiver<Job>, writes: Receiver<Job>) {
    loop {
        let (job, write) = match reads.try_recv() {
            Ok(j) => (j, false),
            Err(_) => select_biased! {
                recv(reads) -> j => match j { Ok(j) => (j, false), Err(_) => return },
                recv(writes) -> j => match j { Ok(j) => (j, true), Err(_) => return },
            },
        };
        let res = if job.ios.is_empty() {
            Ok(())
        } else if write {
            file.write(ring, &job.ios)
        } else {
            file.read(ring, &job.ios)
        };
        (job.done)(res);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvpool_core::AlignedBuf;

    #[test]
    fn done_runs_once_for_any_batch_size() {
        let dir = tempfile::tempdir().unwrap();
        let file = SlotFile::open(&dir.path().join("slots.bin"), 4096, 64, 4, 8).unwrap();
        let dev = Device::start(file, 0);
        let buf = AlignedBuf::new(64 * 4096);
        for n in [0usize, 1, 3, 5, 6, 64] {
            let ios = (0..n).map(|i| SlotIo::whole(i as u32, unsafe { buf.as_ptr().add(i * 4096) }, 4096)).collect();
            let (tx, rx) = crossbeam_channel::bounded(2);
            dev.submit(ios, true, Box::new(move |r| tx.send(r.is_ok()).unwrap()));
            assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(10)), Ok(true), "batch of {n}");
            assert!(rx.recv_timeout(std::time::Duration::from_millis(50)).is_err(), "done called twice for {n}");
        }
    }
}
