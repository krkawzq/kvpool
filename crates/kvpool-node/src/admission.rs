//! Startup memory admission using memcg and host NUMA counters.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Result};
use tracing::{info, warn};

use crate::config::{numa_nodes, AdmissionConfig, AdmissionMode};

const MEMORY_CGROUP_V1: &str = "/sys/fs/cgroup/memory";
const MEMORY_CGROUP_V2: &str = "/sys/fs/cgroup";
// The v1 unlimited sentinel is LONG_MAX rounded down to the page size.
const V1_UNLIMITED: u64 = i64::MAX as u64 - (kvpool_core::PAGE as u64 - 1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CgroupVersion {
    V1,
    V2,
}

impl CgroupVersion {
    fn files(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::V1 => (MEMORY_CGROUP_V1, "memory.limit_in_bytes", "memory.usage_in_bytes"),
            Self::V2 => (MEMORY_CGROUP_V2, "memory.max", "memory.current"),
        }
    }
}

fn cgroup_location(text: &str) -> Option<(CgroupVersion, &Path)> {
    let mut v2 = None;
    for line in text.lines() {
        let Some((hierarchy, rest)) = line.split_once(':') else { continue };
        let Some((controllers, path)) = rest.split_once(':') else { continue };
        let path = Path::new(path);
        if !path.is_absolute() {
            continue;
        }
        if controllers.split(',').any(|name| name == "memory") {
            return Some((CgroupVersion::V1, path));
        }
        if hierarchy == "0" && controllers.is_empty() {
            v2 = Some((CgroupVersion::V2, path));
        }
    }
    v2
}

struct MemoryMount {
    root: PathBuf,
    point: PathBuf,
    charges_hugetlb: bool,
}

fn mountinfo_path(field: &str) -> PathBuf {
    // Mountinfo escapes whitespace and backslashes in path fields.
    PathBuf::from(field.replace("\\040", " ").replace("\\011", "\t").replace("\\012", "\n").replace("\\134", "\\"))
}

fn memory_mounts(mountinfo: &str, version: CgroupVersion) -> impl Iterator<Item = MemoryMount> + '_ {
    mountinfo.lines().filter_map(move |line| {
        let (mount_fields, fs_fields) = line.split_once(" - ")?;
        let mut fields = mount_fields.split_ascii_whitespace().skip(3);
        let root = fields.next()?;
        let mountpoint = fields.next()?;
        let mut fs = fs_fields.split_ascii_whitespace();
        let kind = fs.next()?;
        let options = fs.nth(1)?;
        let options = options.split(',');
        let memory = match version {
            CgroupVersion::V1 => kind == "cgroup" && options.clone().any(|option| option == "memory"),
            CgroupVersion::V2 => kind == "cgroup2",
        };
        memory.then(|| MemoryMount {
            root: mountinfo_path(root),
            point: mountinfo_path(mountpoint),
            charges_hugetlb: version == CgroupVersion::V2 && options.clone().any(|option| option == "memory_hugetlb_accounting"),
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Availability {
    Bytes(i128),
    Unlimited,
    Unavailable,
}

impl Availability {
    fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bytes(left), Self::Bytes(right)) => Self::Bytes(left.min(right)),
            (Self::Bytes(_), _) | (_, Self::Unavailable) => self,
            (_, available) => available,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Memcg {
    available: Availability,
    charges_hugetlb: bool,
}

impl Memcg {
    fn unaccounted(available: Availability) -> Self {
        Self { available, charges_hugetlb: false }
    }
}

fn cgroup_level(version: CgroupVersion, limit: &str, usage: &str) -> Option<Availability> {
    let usage = usage.trim().parse::<u64>().ok()?;
    let limit = limit.trim();
    if matches!((version, limit), (CgroupVersion::V1, "-1") | (CgroupVersion::V2, "max")) {
        return Some(Availability::Unlimited);
    }
    let limit = limit.parse::<u64>().ok()?;
    if version == CgroupVersion::V1 && limit >= V1_UNLIMITED {
        return Some(Availability::Unlimited);
    }
    Some(Availability::Bytes(i128::from(limit) - i128::from(usage)))
}

fn read_cgroup_levels(version: CgroupVersion, mount: &Path, relative: &Path, read: &mut impl FnMut(&Path) -> Option<String>) -> Availability {
    let (_, limit_file, usage_file) = version.files();
    // Avoid walking outside the mount if a cgroup namespace reports "/..".
    let point = if relative.components().all(|part| matches!(part, Component::Normal(_))) { mount.join(relative) } else { mount.to_owned() };
    point.ancestors().take_while(|dir| dir.starts_with(mount)).fold(Availability::Unavailable, |available, dir| {
        let level = read(&dir.join(limit_file)).zip(read(&dir.join(usage_file))).and_then(|(limit, usage)| cgroup_level(version, &limit, &usage));
        available.intersect(level.unwrap_or(Availability::Unavailable))
    })
}

fn memcg_available(cgroup: &str, mountinfo: &str, mut read: impl FnMut(&Path) -> Option<String>) -> Memcg {
    let Some((version, path)) = cgroup_location(cgroup) else { return Memcg::unaccounted(Availability::Unavailable) };
    let (default_mount, _, _) = version.files();
    let default_mount = Path::new(default_mount);
    let mounts: Vec<_> = memory_mounts(mountinfo, version).collect();
    let charges_hugetlb = mounts.iter().any(|mount| mount.charges_hugetlb);
    let mut matching = mounts.iter().filter_map(|mount| path.strip_prefix(&mount.root).ok().map(|relative| (&mount.point, relative))).peekable();
    let available = if matching.peek().is_some() {
        matching.fold(Availability::Unavailable, |available, (mount, relative)| available.intersect(read_cgroup_levels(version, mount, relative, &mut read)))
    } else {
        // A cgroup namespace can expose a path relative to the delegated
        // root. Probe that path, then the visible root's files.
        let mount = match mounts.as_slice() {
            [] => Some(default_mount),
            [mount] => Some(mount.point.as_path()),
            _ => mounts.iter().find(|mount| mount.point == default_mount).map(|mount| mount.point.as_path()),
        };
        mount.map_or(Availability::Unavailable, |mount| read_cgroup_levels(version, mount, path.strip_prefix("/").unwrap(), &mut read))
    };
    Memcg { available, charges_hugetlb }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NumaMemory {
    free: Option<u64>,
    available: Option<i128>,
}

fn parse_numa_meminfo(text: &str) -> NumaMemory {
    let mut free = None;
    let mut active = None;
    let mut inactive = None;
    for line in text.lines() {
        let Some((field, value)) = line.split_once(':') else { continue };
        let counter = match field.split_ascii_whitespace().last() {
            Some("MemFree") => &mut free,
            Some("Active(file)") => &mut active,
            Some("Inactive(file)") => &mut inactive,
            _ => continue,
        };
        let mut fields = value.split_ascii_whitespace();
        *counter = fields.next().and_then(|kb| kb.parse::<u64>().ok()).filter(|_| fields.next() == Some("kB")).and_then(|kb| kb.checked_mul(1024));
    }
    let available = free.zip(active).zip(inactive).map(|((free, active), inactive)| i128::from(free) + i128::from(active) + i128::from(inactive));
    NumaMemory { free, available }
}

fn read_numa_memory(numa: u16) -> NumaMemory {
    std::fs::read_to_string(format!("/sys/devices/system/node/node{numa}/meminfo")).map_or_else(|_| NumaMemory::default(), |text| parse_numa_meminfo(&text))
}

pub(crate) fn numa_free_bytes() -> impl Iterator<Item = (u16, u64)> {
    numa_nodes().into_iter().filter_map(|numa| read_numa_memory(numa).free.map(|free| (numa, free)))
}

#[derive(Debug, PartialEq, Eq)]
struct Check {
    scope: String,
    required: i128,
    available: Availability,
}

impl Check {
    fn headroom(&self) -> Option<i128> {
        match self.available {
            Availability::Bytes(bytes) => Some(bytes.saturating_sub(self.required)),
            _ => None,
        }
    }
}

struct Assessment {
    pool: i128,
    hugetlb: bool,
    overhead: i128,
    checks: Vec<Check>,
}

fn assess(
    cfg: AdmissionConfig,
    partitions: &BTreeMap<u16, u64>,
    strict_numa: bool,
    rails: usize,
    hugetlb: bool,
    memcg: Memcg,
    host: &BTreeMap<u16, NumaMemory>,
) -> Assessment {
    let pool: i128 = partitions.values().copied().map(i128::from).sum();
    let reserve = i128::from(cfg.host_reserve_bytes);
    let pin_factor = rails as i128 * i128::from(cfg.pin_overhead_permille);
    let overhead = pool.saturating_mul(pin_factor) / 1000;
    // HugeTLB pages are already reserved outside host free memory. Charge
    // them to memcg only when its explicit accounting option is visible.
    let ordinary_pool = if hugetlb { 0 } else { pool };
    let memcg_pool = if memcg.charges_hugetlb { pool } else { ordinary_pool };
    let mut checks = vec![Check { scope: "memcg".into(), required: memcg_pool + reserve, available: memcg.available }];
    if strict_numa {
        let reserve_per_node = reserve / partitions.len().max(1) as i128;
        for (&numa, &part) in partitions {
            // Apportion the per-rail cost by mapped bytes, rounding each share down.
            let overhead_share = i128::from(part).saturating_mul(pin_factor) / 1000;
            checks.push(Check {
                scope: format!("numa{numa}"),
                required: if hugetlb { 0 } else { i128::from(part) } + overhead_share + reserve_per_node,
                available: host.get(&numa).and_then(|memory| memory.available).map_or(Availability::Unavailable, Availability::Bytes),
            });
        }
    } else {
        // A partial sum cannot establish whether the entire host fits.
        let available = host.values().map(|memory| memory.available).sum::<Option<i128>>().filter(|_| !host.is_empty());
        checks.push(Check {
            scope: "host".into(),
            required: ordinary_pool + overhead + reserve,
            available: available.map_or(Availability::Unavailable, Availability::Bytes),
        });
    }
    Assessment { pool, hugetlb, overhead, checks }
}

pub(crate) fn check(cfg: AdmissionConfig, partitions: &BTreeMap<u16, u64>, strict_numa: bool, rails: usize, hugetlb: bool) -> Result<Vec<(String, i128)>> {
    check_with(
        cfg,
        partitions,
        strict_numa,
        rails,
        hugetlb,
        || {
            std::fs::read_to_string("/proc/self/cgroup").map_or(Memcg::unaccounted(Availability::Unavailable), |cgroup| {
                let mountinfo = std::fs::read_to_string("/proc/self/mountinfo").unwrap_or_default();
                memcg_available(&cgroup, &mountinfo, |path| std::fs::read_to_string(path).ok())
            })
        },
        || {
            let nodes = if strict_numa { partitions.keys().copied().collect() } else { numa_nodes() };
            nodes.into_iter().map(|numa| (numa, read_numa_memory(numa))).collect()
        },
    )
}

fn check_with(
    cfg: AdmissionConfig,
    partitions: &BTreeMap<u16, u64>,
    strict_numa: bool,
    rails: usize,
    hugetlb: bool,
    memcg: impl FnOnce() -> Memcg,
    host: impl FnOnce() -> BTreeMap<u16, NumaMemory>,
) -> Result<Vec<(String, i128)>> {
    if cfg.mode == AdmissionMode::Off {
        return Ok(Vec::new());
    }
    let report = assess(cfg, partitions, strict_numa, rails, hugetlb, memcg(), &host());
    let mut summary = format!(
        "pool_bytes={} hugetlb={} rails={rails} pin_overhead_bytes={} pin_overhead_permille={} host_reserve_bytes={}",
        report.pool, report.hugetlb, report.overhead, cfg.pin_overhead_permille, cfg.host_reserve_bytes
    );
    let mut missing = false;
    let mut headroom = Vec::new();
    for check in report.checks {
        let _ = write!(summary, " | {} required_bytes={}", check.scope, check.required);
        match check.available {
            Availability::Bytes(bytes) => {
                let delta = check.headroom().unwrap();
                let _ = write!(summary, " available_bytes={bytes} headroom_bytes={delta}");
                headroom.push((check.scope, delta));
            }
            Availability::Unlimited => summary.push_str(" available_bytes=unlimited headroom_bytes=unlimited"),
            Availability::Unavailable => {
                summary.push_str(" available_bytes=unavailable headroom_bytes=unavailable");
                missing = true;
            }
        }
    }
    let insufficient = headroom.iter().any(|(_, bytes)| *bytes < 0);
    if insufficient && cfg.mode == AdmissionMode::Enforce {
        if missing {
            warn!("skipping unavailable startup admission checks");
        }
        bail!("host pool admission rejected: {summary}");
    }
    if insufficient {
        warn!("host pool admission continuing with insufficient memory: {summary}");
    } else if missing {
        warn!("host pool admission skipped unavailable checks: {summary}");
    } else {
        info!("host pool admission passed: {summary}");
    }
    Ok(headroom)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v1_uses_memory_controller_and_root_fallback() {
        let cgroup = "0::/unified\n5:cpu:/cpu\n3:memory:/pods/daemon\n";
        let mountinfo = "12 11 0:7 /pods /sandbox/memory\\040controller ro - cgroup cgroup rw,cpu,memory\n";
        let fixture = BTreeMap::from([
            ("/sandbox/memory controller/memory.limit_in_bytes", "30000"),
            ("/sandbox/memory controller/memory.usage_in_bytes", "2000"),
        ]);
        let read = |path: &Path| fixture.get(path.to_str().unwrap()).map(ToString::to_string);
        assert_eq!(memcg_available(cgroup, mountinfo, read), Memcg::unaccounted(Availability::Bytes(28000)));
        assert_eq!(memcg_available("3:memory:/../daemon\n", mountinfo, read), Memcg::unaccounted(Availability::Bytes(28000)));
        assert_eq!(cgroup_level(CgroupVersion::V1, &V1_UNLIMITED.to_string(), "10"), Some(Availability::Unlimited));
        assert_eq!(
            memcg_available(cgroup, "", |path| match path.to_str().unwrap() {
                "/sys/fs/cgroup/memory/memory.limit_in_bytes" => Some("-1\n".into()),
                "/sys/fs/cgroup/memory/memory.usage_in_bytes" => Some("20\n".into()),
                _ => None,
            }),
            Memcg::unaccounted(Availability::Unlimited),
        );
    }

    #[test]
    fn v2_checks_every_visible_ancestor() {
        let cgroup = "0::/pods/team/daemon\n";
        let mountinfo = concat!(
            "14 11 0:8 /pods/team /sandbox/member ro - cgroup2 cgroup2 rw,memory_hugetlb_accounting\n",
            "15 11 0:8 /pods /sys/fs/cgroup ro - cgroup2 cgroup2 rw,memory_hugetlb_accounting\n",
        );
        let fixture = BTreeMap::from([
            ("/sys/fs/cgroup/team/daemon/memory.max", "max\n"),
            ("/sys/fs/cgroup/team/daemon/memory.current", "3000\n"),
            ("/sys/fs/cgroup/team/memory.max", "8000\n"),
            ("/sys/fs/cgroup/team/memory.current", "7000\n"),
            ("/sys/fs/cgroup/memory.max", "12000\n"),
            ("/sys/fs/cgroup/memory.current", "9000\n"),
        ]);
        let read = |path: &Path| fixture.get(path.to_str().unwrap()).map(ToString::to_string);
        assert_eq!(memcg_available(cgroup, mountinfo, read), Memcg { available: Availability::Bytes(1000), charges_hugetlb: true });
        assert_eq!(memcg_available(cgroup, mountinfo, |_| None), Memcg { available: Availability::Unavailable, charges_hugetlb: true });
        assert_eq!(
            memcg_available(cgroup, &mountinfo.replace(",memory_hugetlb_accounting", ""), read),
            Memcg::unaccounted(Availability::Bytes(1000)),
        );
        assert_eq!(cgroup_level(CgroupVersion::V2, "1024", "1200"), Some(Availability::Bytes(-176)));
    }

    #[test]
    fn numa_meminfo_uses_free_and_reclaimable_file_pages() {
        let meminfo = "Node 1 MemFree:  2000 kB\nNode 1 Active(anon): 6000 kB\nNode 1 Active(file): 700 kB\nNode 1 Inactive(file): 300 kB\n";
        assert_eq!(parse_numa_meminfo(meminfo), NumaMemory { free: Some(2_048_000), available: Some(3_072_000) });
        assert_eq!(parse_numa_meminfo("Node 1 MemFree: 2000 kB"), NumaMemory { free: Some(2_048_000), available: None });
        assert_eq!(parse_numa_meminfo("unreadable"), NumaMemory::default());
    }

    #[test]
    fn admission_checks_memcg_and_numa_independently() {
        let cfg = AdmissionConfig { host_reserve_bytes: 200, ..AdmissionConfig::default() };
        let partitions = BTreeMap::from([(0, 3_000), (1, 7_000)]);
        let host = BTreeMap::from([(0, NumaMemory { free: None, available: Some(4_000) }), (1, NumaMemory { free: None, available: Some(7_000) })]);
        let report = assess(cfg, &partitions, true, 2, false, Memcg::unaccounted(Availability::Bytes(10_300)), &host);
        assert_eq!((report.pool, report.overhead), (10_000, 80));
        assert_eq!(
            report.checks,
            vec![
                Check { scope: "memcg".into(), required: 10_200, available: Availability::Bytes(10_300) },
                Check { scope: "numa0".into(), required: 3_124, available: Availability::Bytes(4_000) },
                Check { scope: "numa1".into(), required: 7_156, available: Availability::Bytes(7_000) },
            ]
        );
        assert_eq!(report.checks[2].headroom(), Some(-156));
        let report = assess(cfg, &partitions, false, 2, false, Memcg::unaccounted(Availability::Unavailable), &host);
        assert_eq!(report.checks[0].headroom(), None);
        assert_eq!(report.checks[1].headroom(), Some(720));

        let partial = BTreeMap::from([(0, host[&0]), (1, NumaMemory::default())]);
        let report = assess(cfg, &partitions, false, 2, false, Memcg::unaccounted(Availability::Unavailable), &partial);
        assert_eq!(report.checks[1].available, Availability::Unavailable);
        let report = assess(cfg, &partitions, true, 2, false, Memcg::unaccounted(Availability::Unavailable), &partial);
        assert_eq!(report.checks[1].headroom(), Some(876));
        assert_eq!(report.checks[2].available, Availability::Unavailable);
    }

    #[test]
    fn huge_pages_only_charge_pool_bytes_to_opted_in_memcg() {
        let cfg = AdmissionConfig { host_reserve_bytes: 200, ..AdmissionConfig::default() };
        let partitions = BTreeMap::from([(0, 3_000), (1, 7_000)]);
        let host = BTreeMap::from([(0, NumaMemory { free: None, available: Some(150) }), (1, NumaMemory { free: None, available: Some(180) })]);
        let available = Availability::Bytes(400);
        let unaccounted = assess(cfg, &partitions, true, 2, true, Memcg::unaccounted(available), &host);
        assert_eq!(unaccounted.overhead, 80);
        assert_eq!(unaccounted.checks.iter().map(|check| check.required).collect::<Vec<_>>(), [200, 124, 156]);
        let accounted = assess(cfg, &partitions, false, 2, true, Memcg { available, charges_hugetlb: true }, &host);
        assert_eq!(accounted.checks.iter().map(|check| check.required).collect::<Vec<_>>(), [10_200, 280]);
    }

    #[test]
    fn admission_modes_use_only_available_checks() {
        let cfg = AdmissionConfig { host_reserve_bytes: 200, ..AdmissionConfig::default() };
        let partitions = BTreeMap::from([(0, 3_000)]);
        let memcg = || Memcg::unaccounted(Availability::Bytes(3_100));
        let host = BTreeMap::new;
        let err = check_with(cfg, &partitions, false, 0, false, memcg, host).unwrap_err();
        assert!(err.to_string().contains("memcg required_bytes=3200 available_bytes=3100 headroom_bytes=-100"));
        assert!(err.to_string().contains("host required_bytes=3200 available_bytes=unavailable"));
        let warn = AdmissionConfig { mode: AdmissionMode::Warn, ..cfg };
        assert_eq!(check_with(warn, &partitions, false, 0, false, memcg, host).unwrap(), [("memcg".into(), -100)]);
        let missing_memcg = || Memcg::unaccounted(Availability::Unavailable);
        assert!(check_with(cfg, &partitions, false, 0, false, missing_memcg, host).unwrap().is_empty());
        let off = AdmissionConfig { mode: AdmissionMode::Off, ..cfg };
        assert!(check_with(off, &partitions, false, 0, false, || panic!("read memcg"), || panic!("read host")).unwrap().is_empty());
    }
}
