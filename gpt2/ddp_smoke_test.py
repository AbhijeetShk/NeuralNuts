import os
import shutil
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

import gpt2_train_clean as training


def main():
    distributed, rank, local_rank, world_size, device = (
        training.setup_distributed()
    )

    if not distributed or world_size < 2:
        raise RuntimeError(
            "Run this test with torchrun and at least 2 CUDA GPUs."
        )

    is_master = rank == 0

    smoke_checkpoint_dir = os.path.join(
        os.path.dirname(__file__),
        "checkpoints_ddp_smoke",
    )

    try:
        torch.manual_seed(42)

        if is_master:
            shutil.rmtree(smoke_checkpoint_dir, ignore_errors=True)

        dist.barrier()

        # 1. Test rank-specific data loading.
        data_dir = os.path.join(
            os.path.dirname(__file__),
            "data_fineweb_test",
        )

        train_loader = training.DataLoaderLite(
            B=1,
            T=16,
            data_dir=data_dir,
            split="train",
            process_rank=rank,
            num_processes=world_size,
            device=device,
        )

        val_loader = training.DataLoaderLite(
            B=1,
            T=16,
            data_dir=data_dir,
            split="val",
            process_rank=rank,
            num_processes=world_size,
            device=device,
        )

        x, y = train_loader.next_batch()

        assert x.shape == (1, 16)
        assert y.shape == (1, 16)
        assert torch.equal(x[:, 1:], y[:, :-1])

        position = torch.tensor(
            [train_loader.position],
            device=device,
        )

        positions = [
            torch.zeros_like(position)
            for _ in range(world_size)
        ]

        dist.all_gather(positions, position)

        position_values = [p.item() for p in positions]

        assert len(set(position_values)) == world_size

        if is_master:
            print("Distributed data loading: PASSED")
            print(f"Rank positions: {position_values}")

        # 2. Test gradient synchronization.
        model = nn.Linear(1, 1, bias=False).to(device)

        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=False,
        )

        rank_input = torch.tensor(
            [[float(rank + 1)]],
            device=device,
        )

        loss = model(rank_input).mean()
        loss.backward()

        gradient = model.module.weight.grad.detach().clone()

        gradients = [
            torch.zeros_like(gradient)
            for _ in range(world_size)
        ]

        dist.all_gather(gradients, gradient)

        for other_gradient in gradients:
            assert torch.allclose(
                gradient,
                other_gradient,
                atol=1e-7,
            )

        optimizer.step()

        if is_master:
            print("Gradient synchronization: PASSED")

        # 3. Test the project's actual checkpoint function.
        training.CHECKPOINT_DIR = smoke_checkpoint_dir

        saved_weight = model.module.weight.detach().clone()
        saved_position = train_loader.position

        checkpoint_path = training.save_checkpoint(
            model,
            optimizer,
            scaler,
            train_loader,
            val_loader,
            1,
        )

        dist.barrier()

        expected_path = os.path.join(
            smoke_checkpoint_dir,
            "checkpoint_00000001.pt",
        )

        assert os.path.isfile(expected_path)
        assert os.path.getsize(expected_path) > 0

        if is_master:
            print("Distributed checkpoint saving: PASSED")

        # 4. Test restoration on every rank.
        with torch.no_grad():
            model.module.weight.add_(100.0)

        train_loader.next_batch()

        restored_step = training.load_checkpoint(
            model,
            optimizer,
            scaler,
            train_loader,
            val_loader,
            expected_path,
            device,
        )

        assert restored_step == 1
        assert torch.allclose(
            model.module.weight,
            saved_weight,
        )
        assert train_loader.position == saved_position

        if is_master:
            print("Distributed checkpoint restoration: PASSED")

        dist.barrier()

        if is_master:
            shutil.rmtree(smoke_checkpoint_dir)
            print("\nAll DDP smoke tests PASSED.")

        dist.barrier()

    finally:
        training.cleanup_distributed()


if __name__ == "__main__":
    main()
