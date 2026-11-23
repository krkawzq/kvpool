//! Per-device I/O threads. Each thread owns one io_uring of the device's slot
//! file. Reads on the request's critical path get priority in bounded bursts,
//! so continuous promotions cannot starve background write-back.

use std::sync::Arc;

use crossbeam_channel::{never, select_biased, unbounded, Receiver, Sender};
use kvpool_core::slotfile::{SlotFile, SlotIo};

pub type Done = Box<dyn FnOnce(kvpool_core::Result<()>) + Send>;

#[cfg(test)]
const READ_BURST: usize = 8;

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
    pub fn start(file: SlotFile, dev: usize, read_burst: usize) -> Device {
        let file = Arc::new(file);
        let (reads, read_rx) = unbounded::<Job>();
        let (writes, write_rx) = unbounded::<Job>();
        for ring in 0..file.rings() {
            let (f, r, w) = (file.clone(), read_rx.clone(), write_rx.clone());
            std::thread::Builder::new().name(format!("io-d{dev}-r{ring}")).spawn(move || serve(f, ring, r, w, read_burst)).expect("spawn io thread");
        }
        Device { file, reads, writes }
    }

    /// Queues `ios` as one job for whichever ring is free next.
    /// # Safety
    /// Buffers must stay alive through `done`; read destinations must be exclusive,
    /// and write sources must remain immutable until then.
    pub unsafe fn submit_part(&self, ios: Vec<SlotIo>, write: bool, done: Done) {
        let tx = if write { &self.writes } else { &self.reads };
        tx.send(Job { ios, done }).expect("io threads are alive");
    }

    /// Splits `ios` into one job per ring so a large batch uses every ring,
    /// and calls `done` once with the first error, after all parts finish.
    /// # Safety
    /// The same buffer ownership rules as `submit_part` apply through `done`.
    pub unsafe fn submit(&self, ios: Vec<SlotIo>, write: bool, done: Done) {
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

fn serve(file: Arc<SlotFile>, ring: usize, mut reads: Receiver<Job>, mut writes: Receiver<Job>, read_burst: usize) {
    let (mut reads_open, mut writes_open) = (true, true);
    let mut consecutive_reads = 0;
    while reads_open || writes_open {
        let pending_write = if consecutive_reads >= read_burst { writes.try_recv().ok() } else { None };
        let (job, write) = if let Some(job) = pending_write {
            (job, true)
        } else {
            select_biased! {
                recv(reads) -> j => match j {
                    Ok(j) => (j, false),
                    Err(_) => { reads_open = false; reads = never(); continue; },
                },
                recv(writes) -> j => match j {
                    Ok(j) => (j, true),
                    Err(_) => { writes_open = false; writes = never(); continue; },
                },
            }
        };
        consecutive_reads = if write { 0 } else { (consecutive_reads + 1).min(read_burst) };
        let res = if job.ios.is_empty() {
            Ok(())
        } else if write {
            unsafe { file.write(ring, &job.ios) }
        } else {
            unsafe { file.read(ring, &job.ios) }
        };
        (job.done)(res);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvpool_core::{AlignedBuf, PAGE};

    #[test]
    fn done_runs_once_for_any_batch_size() {
        let dir = tempfile::tempdir().unwrap();
        let file = SlotFile::open(&dir.path().join("slots.bin"), 4096, 64, 4, 8, false).unwrap();
        let dev = Device::start(file, 0, READ_BURST);
        let buf = AlignedBuf::new(64 * 4096);
        for n in [0usize, 1, 3, 5, 6, 64] {
            let ios = (0..n).map(|i| SlotIo::whole(i as u32, unsafe { buf.as_ptr().add(i * 4096) }, 4096)).collect();
            let (tx, rx) = crossbeam_channel::bounded(2);
            unsafe { dev.submit(ios, true, Box::new(move |r| tx.send(r.is_ok()).unwrap())) };
            assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(10)), Ok(true), "batch of {n}");
            assert!(rx.recv_timeout(std::time::Duration::from_millis(50)).is_err(), "done called twice for {n}");
        }
    }

    #[test]
    fn device_drop_drains_writes_after_the_read_channel_closes() {
        let dir = tempfile::tempdir().unwrap();
        let file = Arc::new(SlotFile::open(&dir.path().join("slots.bin"), 4096, 1, 1, 2, false).unwrap());
        let (reads, read_rx) = unbounded();
        let (writes, write_rx) = unbounded();
        let mut buf = AlignedBuf::new(4096);
        buf.as_mut_slice().fill(0x29);
        let (tx, rx) = crossbeam_channel::bounded(1);
        writes.send(Job { ios: vec![SlotIo::whole(0, buf.as_ptr(), 4096)], done: Box::new(move |r| tx.send(r).unwrap()) }).unwrap();
        drop(reads);
        drop(writes);
        // Start only after both senders have closed, making the queue order deterministic.
        let f = file.clone();
        std::thread::spawn(move || serve(f, 0, read_rx, write_rx, READ_BURST)).join().unwrap();
        rx.recv().unwrap().unwrap();
        buf.as_mut_slice().fill(0);
        unsafe { file.read(0, &[SlotIo::whole(0, buf.as_ptr(), 4096)]) }.unwrap();
        assert!(buf.as_slice().iter().all(|&b| b == 0x29));
    }

    #[test]
    fn pending_write_progresses_before_a_queued_read_backlog_drains() {
        let dir = tempfile::tempdir().unwrap();
        let file = Arc::new(SlotFile::open(&dir.path().join("slots.bin"), PAGE, 1, 1, 2, false).unwrap());
        let (reads, read_rx) = unbounded();
        let (writes, write_rx) = unbounded();
        let n = READ_BURST + 1;
        let read_buf = AlignedBuf::new(n * PAGE);
        let mut write_buf = AlignedBuf::new(PAGE);
        write_buf.as_mut_slice().fill(0x6d);
        let (tx, rx) = unbounded();
        for i in 0..n {
            let tx = tx.clone();
            reads
                .send(Job {
                    ios: vec![SlotIo::whole(0, unsafe { read_buf.as_ptr().add(i * PAGE) }, PAGE)],
                    done: Box::new(move |res| {
                        res.unwrap();
                        tx.send(false).unwrap();
                    }),
                })
                .unwrap();
        }
        let completed = tx.clone();
        writes
            .send(Job {
                ios: vec![SlotIo::whole(0, write_buf.as_ptr(), PAGE)],
                done: Box::new(move |res| {
                    res.unwrap();
                    completed.send(true).unwrap();
                }),
            })
            .unwrap();
        drop(reads);
        drop(writes);
        drop(tx);
        serve(file, 0, read_rx, write_rx, READ_BURST);
        let events: Vec<_> = rx.iter().collect();
        assert_eq!(events.iter().filter(|&&write| write).count(), 1);
        assert_eq!(events.last(), Some(&false), "reads still queued when write-back runs");
        assert!(read_buf.as_slice()[..PAGE].iter().all(|&b| b == 0));
        assert!(read_buf.as_slice()[(n - 1) * PAGE..].iter().all(|&b| b == 0x6d));
    }
}
