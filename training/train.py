import os
import random
from datetime import datetime

from tqdm import tqdm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from AAProDataset import AAProHybridDataset
from dataset import L2rAbdomenDataset

import icon_registration as icon
import icon_registration.networks as networks
from icon_registration.losses import ICONLoss, to_floats

from unigradicon import make_network

# Reduce CUDA allocator fragmentation. Must be set before any CUDA allocations.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

input_shape = [1, 1, 175, 175, 175]

# Per-GPU batch size (unchanged semantics from the DP version, where
# BATCH_SIZE was multiplied by GPUS for a single process). Under DDP each
# rank runs its own process with this batch size, so global batch size is
# still BATCH_SIZE * WORLD_SIZE.
BATCH_SIZE = 8
BATCH_SIZE_STAGE2 = 6
EXP_DIR = "../results/unigradiconFINETUNE_V4/"
DATA_NUM = 1000000
LR = 0.00005
PAIRED_RATIO = 0.7
LAMBDA = 2.0

DATASET_PATH = "/projects/bodymaps/Data/image_only/AbdomenAtlasPro/AbdomenAtlasPro"

MINDSSC_dilation = 2
MINDSSC_radius = 1


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def setup_ddp():
    """Initialise the process group. Expects to be launched via torchrun,
    which sets RANK, LOCAL_RANK, and WORLD_SIZE env vars automatically."""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def make_output_dir(root: str, local_rank: int) -> str:
    """Create a timestamped run directory under *root* and return its path.
    Only rank 0 creates the directory; all ranks then sync on the same
    timestamp via broadcast so every process agrees on output_dir."""
    if is_main_process():
        run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
    else:
        run_name = None

    if dist.is_initialized():
        obj_list = [run_name]
        dist.broadcast_object_list(obj_list, src=0)
        run_name = obj_list[0]

    output_dir = os.path.join(root, run_name) + "/"
    if is_main_process():
        os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)
    if dist.is_initialized():
        dist.barrier()
    return output_dir


def write_stats(writer, stats: ICONLoss, ite, prefix=""):
    if writer is None:
        return
    for k, v in to_floats(stats)._asdict().items():
        writer.add_scalar(f"{prefix}{k}", v, ite)


def get_train_dataset():
    return AAProHybridDataset(
        data_path=DATASET_PATH,
        ids_csv="/projects/bodymaps/Rohin/AAProUniGradICONTrain/datafiles/UCSF_133k.csv",
        paired_csv="/projects/bodymaps/Rohin/AAProUniGradICONTrain/datafiles/UCSF_all_datapairs.csv",
        desired_shape=input_shape[2:],
        device="cpu",
        num_datapoints=DATA_NUM,
        paired_ratio=PAIRED_RATIO
    )


def get_val_dataset():
    return L2rAbdomenDataset(
        desired_shape=input_shape[2:], device="cpu", data_num=1000
    )


def augment(image_A, image_B):
    while image_A.dim() > 5:
        image_A = image_A.squeeze(2)
    while image_B.dim() > 5:
        image_B = image_B.squeeze(2)

    device = image_A.device
    identity_list = []
    for i in range(image_A.shape[0]):
        identity = torch.tensor(
            [[[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]],
            dtype=torch.float32,
            device=device,
        )
        idxs = set((0, 1, 2))
        for j in range(3):
            k = random.choice(list(idxs))
            idxs.remove(k)
            identity[0, j, k] = 1
        signs = torch.randint(0, 2, identity.shape,
                              device=device).float() * 2 - 1
        identity = identity * signs
        identity_list.append(identity)

    identity = torch.cat(identity_list)

    def _warp(image, base_identity):
        noise = torch.randn((image.shape[0], 3, 4), device=device)
        forward = base_identity + 0.05 * noise

        grid_shape = [image.shape[0], 1] + list(image.shape[-3:])
        forward_grid = F.affine_grid(forward, grid_shape, align_corners=False)

        if image.shape[1] > 1:
            warped_img = F.grid_sample(
                image[:, :1], forward_grid, padding_mode="border", align_corners=False
            )
            warped_seg = F.grid_sample(
                image[:, 1:],
                forward_grid,
                mode="nearest",
                padding_mode="border",
                align_corners=False,
            )
            return torch.cat([warped_img, warped_seg], dim=1)
        else:
            return F.grid_sample(
                image, forward_grid, padding_mode="border", align_corners=False
            )

    warped_A = _warp(image_A, identity)
    warped_B = _warp(image_B, identity)
    return warped_A, warped_B


def train_kernel(optimizer, net, moving_image, fixed_image, writer, ite):
    optimizer.zero_grad()
    loss_object = net(moving_image, fixed_image)
    loss = torch.mean(loss_object.all_loss)
    loss.backward()
    optimizer.step()
    if is_main_process():
        write_stats(writer, loss_object, ite, prefix="train/")


def train(
    net,
    optimizer,
    data_loader,
    val_data_loader,
    output_dir,
    local_rank,
    steps=200,
    eval_period=-1,
    save_period=-1,
    step_callback=(lambda net: None),
    unwrapped_net=None,
    data_augmenter=None,
    sampler=None,
):
    """DDP-aware training loop. Only rank 0 writes tensorboard logs and
    checkpoints; all ranks participate in forward/backward/optimizer steps.

    Training is step-based: the dataloader is cycled infinitely. Because
    DistributedSampler shards data across ranks, we call sampler.set_epoch()
    each time we wrap around so shuffling differs epoch to epoch (otherwise
    every "epoch" would produce the exact same per-rank shard order).
    """
    writer = None
    if is_main_process():
        from torch.utils.tensorboard import SummaryWriter
        ckpt_dir = os.path.join(output_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        writer = SummaryWriter(
            os.path.join(output_dir, "logs",
                         datetime.now().strftime("%Y%m%d-%H%M%S")),
            flush_secs=30,
        )

    if unwrapped_net is None:
        unwrapped_net = net

    def _infinite_loader(loader, sampler):
        epoch = 0
        while True:
            if sampler is not None:
                sampler.set_epoch(epoch)
            for batch in loader:
                yield batch
            epoch += 1

    data_iter = _infinite_loader(data_loader, sampler)

    iterator = range(steps)
    if is_main_process():
        iterator = tqdm(iterator, desc="training steps")

    for step in iterator:
        moving_image, fixed_image = next(data_iter)
        moving_image = moving_image.cuda(local_rank, non_blocking=True)
        fixed_image = fixed_image.cuda(local_rank, non_blocking=True)

        if data_augmenter is not None:
            with torch.no_grad():
                moving_image, fixed_image = data_augmenter(
                    moving_image, fixed_image)

        train_kernel(optimizer, net, moving_image, fixed_image, writer, step)
        step_callback(unwrapped_net)

        if is_main_process() and save_period > 0 and step % save_period == 0:
            torch.save(
                optimizer.state_dict(),
                os.path.join(output_dir, "checkpoints", f"optimizer_weights_{step}"),
            )
            torch.save(
                unwrapped_net.regis_net.state_dict(),
                os.path.join(output_dir, "checkpoints", f"network_weights_{step}"),
            )

        if is_main_process() and eval_period > 0 and step % eval_period == 0:
            visualization_moving, visualization_fixed = next(
                iter(val_data_loader))
            visualization_moving = visualization_moving[:, :1].cuda(local_rank)
            visualization_fixed = visualization_fixed[:, :1].cuda(local_rank)

            unwrapped_net.eval()
            with torch.no_grad():
                eval_loss = unwrapped_net(
                    visualization_moving, visualization_fixed)
                write_stats(writer, eval_loss, step, prefix="val/")
                warped = unwrapped_net.warped_image_A.cpu()
                del eval_loss
                unwrapped_net.clean()
            unwrapped_net.train()

            def render(im):
                if len(im.shape) == 5:
                    im = im[:, :, :, im.shape[3] // 2]
                if torch.min(im) < 0:
                    im = im - torch.min(im)
                if torch.max(im) > 1:
                    im = im / torch.max(im)
                return im[:4, [0, 0, 0]].detach().cpu()

            writer.add_images(
                "moving_image", render(visualization_moving[:4]), step, dataformats="NCHW"
            )
            writer.add_images(
                "fixed_image", render(visualization_fixed[:4]), step, dataformats="NCHW"
            )
            writer.add_images(
                "warped_moving_image", render(warped), step, dataformats="NCHW"
            )
            writer.add_images(
                "difference",
                render(
                    torch.clip(
                        (warped[:4, :1] -
                         visualization_fixed[:4, :1].cpu()) + 0.5,
                        0,
                        1,
                    )
                ),
                step,
                dataformats="NCHW",
            )

        # All ranks must reach this point together before the next step,
        # otherwise a rank waiting on rank 0's checkpoint/eval I/O could
        # drift and cause NCCL timeouts on the next all-reduce.
        if dist.is_initialized():
            dist.barrier()

    if is_main_process():
        torch.save(
            optimizer.state_dict(),
            os.path.join(output_dir, "checkpoints", f"optimizer_weights_{steps}"),
        )
        torch.save(
            unwrapped_net.regis_net.state_dict(),
            os.path.join(output_dir, "checkpoints", f"network_weights_{steps}"),
        )
    if dist.is_initialized():
        dist.barrier()


def _load_checkpoint(path: str):
    return torch.load(path, map_location="cpu", weights_only=False)


def train_two_stage(
    input_shape,
    train_dataset,
    val_dataset,
    output_dir,
    local_rank,
    steps,
    eval_period,
    save_period,
    resume_from,
    resume_from_stage2,
    start_stage2_from_stage1="",
    learning_rate=0.00005,
):
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    world_size = dist.get_world_size()

    # ── Data loaders (rebuilt here so we can attach DistributedSampler) ─────
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=dist.get_rank(), shuffle=True
    )
    dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        num_workers=8,
        drop_last=True,
        pin_memory=True,
    )

    train_sampler_stage2 = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=dist.get_rank(), shuffle=True
    )
    dataloader_stage2 = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE_STAGE2,
        sampler=train_sampler_stage2,
        num_workers=8,
        drop_last=True,
        pin_memory=True,
    )

    # Validation is only ever read on rank 0 (see eval block in `train`), so
    # it doesn't need a DistributedSampler -- a plain shuffled loader is fine.
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=16,
        drop_last=True,
    )

    # ── Stage 1 ──────────────────────────────────────────────────────────────
    if not resume_from_stage2 and not start_stage2_from_stage1:
        net = make_network(input_shape, include_last_step=False,
                           loss_fn=icon.MINDSSC(MINDSSC_radius, MINDSSC_dilation), lmbda=LAMBDA)

        if resume_from:
            if is_main_process():
                print("Resuming stage 1 from:", resume_from)
            net.regis_net.load_state_dict(_load_checkpoint(resume_from))

        net = net.cuda(local_rank)
        # find_unused_parameters=False: set True only if you hit "expected
        # to mark a variable ready" errors from conditional branches in the
        # loss/network forward pass.
        net_par = DDP(net, device_ids=[local_rank], output_device=local_rank)

        optimizer = torch.optim.Adam(net_par.parameters(), lr=learning_rate)

        if resume_from:
            opt_ckpt = resume_from.replace(
                "network_weights_", "optimizer_weights_")
            optimizer.load_state_dict(_load_checkpoint(opt_ckpt))

        net_par.train()
        if is_main_process():
            print("Starting Stage 1 training.")

        stage1_dir = os.path.join(output_dir, "stage1") + "/"
        if is_main_process():
            os.makedirs(os.path.join(stage1_dir, "checkpoints"), exist_ok=True)
        if dist.is_initialized():
            dist.barrier()

        train(
            net_par,
            optimizer,
            dataloader,
            val_dataloader,
            output_dir=stage1_dir,
            local_rank=local_rank,
            unwrapped_net=net,
            steps=steps[0],
            eval_period=eval_period,
            save_period=save_period,
            data_augmenter=augment,
            sampler=train_sampler,
        )

        if is_main_process():
            stage1_final = os.path.join(
                stage1_dir, "checkpoints", "Step_1_final.trch")
            torch.save(net.regis_net.state_dict(), stage1_final)
            print(f"Stage 1 complete. Weights saved to {stage1_final}")

        # All ranks need the state dict in memory to seed stage 2 (only rank
        # 0 writes it to disk, but every rank keeps its own copy of net).
        stage1_state_dict = net.regis_net.state_dict()

        del net, net_par, optimizer
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()

    # ── Stage 2 ──────────────────────────────────────────────────────────────
    net_2 = make_network(input_shape, include_last_step=True,
                         loss_fn=icon.MINDSSC(MINDSSC_radius, MINDSSC_dilation), lmbda=LAMBDA)

    if resume_from_stage2:
        if is_main_process():
            print("Resuming stage 2 from:", resume_from_stage2)
        net_2.regis_net.load_state_dict(_load_checkpoint(resume_from_stage2))
    elif start_stage2_from_stage1:
        if is_main_process():
            print("Seeding stage 2 from stage 1 final weights:",
                  start_stage2_from_stage1)
        net_2.regis_net.netPhi.load_state_dict(
            _load_checkpoint(start_stage2_from_stage1))
    else:
        net_2.regis_net.netPhi.load_state_dict(stage1_state_dict)

    net_2 = net_2.cuda(local_rank)
    net_2_par = DDP(net_2, device_ids=[local_rank], output_device=local_rank)

    optimizer = torch.optim.Adam(net_2_par.parameters(), lr=learning_rate)

    if resume_from_stage2:
        opt_ckpt = resume_from_stage2.replace(
            "network_weights_", "optimizer_weights_")
        optimizer.load_state_dict(_load_checkpoint(opt_ckpt))

    net_2_par.train()
    if is_main_process():
        print("Starting Stage 2 training.")

    stage2_dir = os.path.join(output_dir, "stage2") + "/"
    if is_main_process():
        os.makedirs(os.path.join(stage2_dir, "checkpoints"), exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    train(
        net_2_par,
        optimizer,
        dataloader_stage2,
        val_dataloader,
        output_dir=stage2_dir,
        local_rank=local_rank,
        unwrapped_net=net_2,
        steps=steps[1],
        eval_period=eval_period,
        save_period=save_period,
        data_augmenter=augment,
        sampler=train_sampler_stage2,
    )

    if is_main_process():
        stage2_final = os.path.join(stage2_dir, "checkpoints", "Step_2_final.trch")
        torch.save(net_2.regis_net.state_dict(), stage2_final)
        print(f"Stage 2 complete. Weights saved to {stage2_final}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume_from", required=False, default="",
        help="Resume an interrupted stage 1 run (loads network + optimizer state).",
    )
    parser.add_argument(
        "--resume_from_stage2", required=False, default="",
        help="Resume an interrupted stage 2 run. Skips stage 1 entirely and "
             "restores the stage 2 network + optimizer from this checkpoint path.",
    )
    parser.add_argument(
        "--start_stage2_from_stage1", required=False, default="",
        help="Skip stage 1 and start stage 2 fresh, seeding net_2.regis_net.netPhi "
             "from the given stage 1 final checkpoint (e.g. Step_1_final.trch). "
             "Use when stage 1 completed but stage 2 crashed before saving any checkpoint.",
    )
    args = parser.parse_args()

    if args.resume_from and args.resume_from_stage2:
        raise ValueError(
            "--resume_from and --resume_from_stage2 are mutually exclusive.")
    if args.start_stage2_from_stage1 and args.resume_from_stage2:
        raise ValueError(
            "--start_stage2_from_stage1 and --resume_from_stage2 are mutually exclusive.")
    if args.start_stage2_from_stage1 and args.resume_from:
        raise ValueError(
            "--start_stage2_from_stage1 and --resume_from are mutually exclusive.")

    local_rank = setup_ddp()

    try:
        output_dir = make_output_dir(EXP_DIR, local_rank)
        if is_main_process():
            print(f"Output directory: {output_dir}")

        train_dataset = get_train_dataset()
        val_dataset = get_val_dataset()

        if is_main_process():
            print("Finished data loading.")

        train_two_stage(
            input_shape,
            train_dataset,
            val_dataset,
            output_dir=output_dir,
            local_rank=local_rank,
            # try to maintain approximately 4:1 ratio from unigradicon
            steps=[8000, 14_000],
            eval_period=2000,
            save_period=2000,
            resume_from=args.resume_from,
            resume_from_stage2=args.resume_from_stage2,
            start_stage2_from_stage1=args.start_stage2_from_stage1,
            learning_rate=LR,
        )
    finally:
        cleanup_ddp()