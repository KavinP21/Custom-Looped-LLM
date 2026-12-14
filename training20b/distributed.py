"""Run the existing campaign on one or two GPUs on the same node."""
import argparse
from datetime import timedelta
import os
import signal
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .config import load_config
from .parallel import TrainingGroup
from .train import train


def initialize_group():
    size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    if size not in (1, 2) or rank >= size or torch.cuda.device_count() < size:
        raise RuntimeError('Expected one or two visible CUDA devices on a single node')
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    if size > 1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=5), device_id=device)
    return TrainingGroup(device, rank, size)


def run_rank(rank, size, port, config_path, segment_seconds):
    os.environ.update(WORLD_SIZE=str(size), LOCAL_RANK=str(rank), RANK=str(rank),
                      MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    group = initialize_group()
    try:
        train(load_config(config_path), segment_seconds=segment_seconds, group=group)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--segment-seconds', type=int, required=True)
    parser.add_argument('--gpus', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.gpus == 1:
        run_rank(0, 1, 0, args.config, args.segment_seconds)
        return
    with socket.socket() as rendezvous:
        rendezvous.bind(('127.0.0.1', 0))
        port = rendezvous.getsockname()[1]
    workers = mp.spawn(run_rank, args=(2, port, args.config, args.segment_seconds), nprocs=2, join=False)

    def stop_workers(signum, _frame):
        for process in workers.processes:
            if process.is_alive():
                os.kill(process.pid, signum)

    signal.signal(signal.SIGUSR1, stop_workers)
    signal.signal(signal.SIGTERM, stop_workers)
    while not workers.join():
        pass


if __name__ == '__main__':
    main()
