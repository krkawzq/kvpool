//! CPU sets, thread affinity and NUMA memory placement (Linux).

use std::io;

/// Parses a kernel CPU list such as `0-3,8,10-11`.
pub fn parse_cpulist(s: &str) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (usize, usize) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
                if b < a {
                    return None;
                }
                out.extend(a..=b);
            }
            None => out.push(part.trim().parse().ok()?),
        }
    }
    Some(out)
}

/// CPUs of NUMA node `node`, or `None` if the node is unknown.
pub fn node_cpus(node: u16) -> Option<Vec<usize>> {
    let s = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/cpulist")).ok()?;
    parse_cpulist(&s)
}

/// NUMA node of a PCI device given its bus id (`0000:19:00.0`), if known.
pub fn pci_numa_node(bus_id: &str) -> Option<u16> {
    let s = std::fs::read_to_string(format!("/sys/bus/pci/devices/{}/numa_node", bus_id.to_ascii_lowercase())).ok()?;
    let n: i32 = s.trim().parse().ok()?;
    u16::try_from(n).ok()
}

/// CPUs this thread may run on.
pub fn allowed_cpus() -> Vec<usize> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Vec::new();
        }
        (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect()
    }
}

/// Restricts the calling thread to `cpus`.
pub fn pin_thread(cpus: &[usize]) -> io::Result<()> {
    if cpus.is_empty() {
        return Ok(());
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            if c < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(c, &mut set);
            }
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// CPU set for the copy threads: the explicit list if given, else the CPUs
/// of `numa` this process may use, else every allowed CPU. Each entry is the
/// set one thread is pinned to.
pub fn copy_thread_cpus(threads: usize, explicit: &[usize], numa: Option<u16>) -> Vec<Vec<usize>> {
    if !explicit.is_empty() {
        return (0..threads).map(|i| vec![explicit[i % explicit.len()]]).collect();
    }
    let allowed = allowed_cpus();
    let set = numa
        .and_then(node_cpus)
        .map(|node| node.into_iter().filter(|c| allowed.contains(c)).collect::<Vec<_>>())
        .filter(|s| !s.is_empty())
        .unwrap_or(allowed);
    vec![set; threads]
}

const MPOL_PREFERRED: libc::c_long = 1;
const MPOL_BIND: libc::c_long = 2;

/// Places the pages of `[addr, addr + len)` on `node` (preferred, or strictly
/// with `strict`). Must be called before the pages are touched.
pub fn bind_memory(addr: *mut u8, len: usize, node: u16, strict: bool) -> io::Result<()> {
    let mut mask = [0u64; 16];
    let n = node as usize;
    if n >= mask.len() * 64 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "NUMA node out of range"));
    }
    mask[n / 64] |= 1 << (n % 64);
    let mode = if strict { MPOL_BIND } else { MPOL_PREFERRED };
    let r = unsafe { libc::syscall(libc::SYS_mbind, addr as libc::c_long, len as libc::c_long, mode, mask.as_ptr() as libc::c_long, (mask.len() * 64 + 1) as libc::c_long, 0 as libc::c_long) };
    if r != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Anonymous private mapping of `len` bytes, placed on `numa` when given,
/// backed by transparent huge pages where the kernel allows, and touched so
/// every page is resident.
pub struct HostBuffer {
    pub ptr: *mut u8,
    pub len: usize,
}

// SAFETY: plain memory; synchronisation is the users' business.
unsafe impl Send for HostBuffer {}
unsafe impl Sync for HostBuffer {}

impl HostBuffer {
    pub(super) fn allocation_len(len: usize) -> Option<usize> {
        const ALIGN: usize = 2 << 20;
        len.max(1).checked_add(ALIGN - 1).map(|rounded| rounded & !(ALIGN - 1))
    }

    pub fn new(len: usize, numa: Option<u16>) -> io::Result<HostBuffer> {
        let len = Self::allocation_len(len).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "host buffer size overflow"))?;
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let ptr = ptr as *mut u8;
        unsafe { libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_HUGEPAGE) };
        if let Some(node) = numa {
            // Placement is best effort: a process confined to other nodes
            // still gets working (if remote) staging.
            let _ = bind_memory(ptr, len, node, false);
        }
        unsafe { std::ptr::write_bytes(ptr, 0, len) };
        Ok(HostBuffer { ptr, len })
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpulists_parse() {
        assert_eq!(parse_cpulist("0-3,8,10-11\n"), Some(vec![0, 1, 2, 3, 8, 10, 11]));
        assert_eq!(parse_cpulist("5"), Some(vec![5]));
        assert_eq!(parse_cpulist(""), Some(vec![]));
        assert_eq!(parse_cpulist("3-1"), None);
        assert_eq!(parse_cpulist("x"), None);
    }

    #[test]
    fn copy_threads_get_cpu_sets() {
        let sets = copy_thread_cpus(3, &[4, 5], None);
        assert_eq!(sets, vec![vec![4], vec![5], vec![4]]);
        let allowed = allowed_cpus();
        let sets = copy_thread_cpus(2, &[], None);
        assert_eq!(sets, vec![allowed.clone(), allowed]);
        // An unknown node falls back to the allowed set.
        let sets = copy_thread_cpus(1, &[], Some(999));
        assert_eq!(sets[0], allowed_cpus());
    }

    #[test]
    fn host_buffers_are_zeroed_and_writable() {
        let b = HostBuffer::new(4 << 20, Some(0)).unwrap();
        assert!(b.len >= 4 << 20);
        unsafe {
            assert_eq!(*b.ptr.add(12345), 0);
            *b.ptr.add(12345) = 7;
            assert_eq!(*b.ptr.add(12345), 7);
        }
    }
}
