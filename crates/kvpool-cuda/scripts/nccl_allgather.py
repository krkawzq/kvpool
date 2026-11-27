"""All-gather cost of a sharded load's gather area over NCCL (test helper).

Measures ``all_gather_into_tensor`` of the gather area that ``stage``
produces for ``n`` slots on ``--ranks`` GPUs (each rank contributes
``padded_shard_slots(n, ranks) * section`` bytes), the collective step that
``kvpool.collective.load_sharded`` runs between ``stage`` and ``scatter``.
Uses torch only here; the engine itself has no torch dependency.

    python nccl_allgather.py --ranks 2 --section 116928 --slots 16,128,512,1563
"""

import argparse
import json
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, args: argparse.Namespace) -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29571")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=args.ranks)
    for n in [int(x) for x in args.slots.split(",")]:
        shard = -(-n // args.ranks) * args.section
        area = torch.empty(args.ranks * shard, dtype=torch.uint8, device="cuda")
        mine = area[rank * shard : (rank + 1) * shard]
        for _ in range(5):
            dist.all_gather_into_tensor(area, mine)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(args.iters):
            start.record()
            dist.all_gather_into_tensor(area, mine)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        times.sort()
        ms = times[len(times) // 2]
        if rank == 0:
            total = n * args.section
            print(json.dumps({"bench": "nccl_allgather", "ranks": args.ranks, "slots": n, "mb": round(total / 1e6, 1), "ms_p50": round(ms, 3), "gather_gb_s": round(args.ranks * shard / ms / 1e6, 1)}))
    dist.destroy_process_group()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ranks", type=int, default=2)
    p.add_argument("--section", type=int, default=116928)
    p.add_argument("--slots", default="16,128,512,1563")
    p.add_argument("--iters", type=int, default=20)
    args = p.parse_args()
    mp.spawn(worker, args=(args,), nprocs=args.ranks)


if __name__ == "__main__":
    main()
