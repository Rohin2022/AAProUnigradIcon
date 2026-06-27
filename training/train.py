import os
import random
from datetime import datetime

from tqdm import tqdm
import torch
import torch.nn.functional as F
from AAProDataset import AAProHybridDataset
from dataset import L2rAbdomenDataset
from torch.utils.data import DataLoader

import icon_registration as icon
import icon_registration.networks as networks
from icon_registration.losses import ICONLoss, to_floats

from unigradicon import make_network

input_shape = [1, 1, 175, 175, 175]

BATCH_SIZE = 10
device_ids = [0]
GPUS = len(device_ids)
EXP_DIR = "../results/unigradiconV1/"
DATA_NUM = 1000000

DATASET_PATH = "/projects/bodymaps/Data/image_only/AbdomenAtlasPro/AbdomenAtlasPro"


def make_output_dir(root: str) -> str:
    """Create a timestamped run directory under *root* and return its path."""
    run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = os.path.join(root, run_name) + "/"
    os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)
    return output_dir


def write_stats(writer, stats: ICONLoss, ite, prefix=""):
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
        paired_ratio=0.3
    )


def get_val_dataset():
    return L2rAbdomenDataset(
        desired_shape=input_shape[2:], device="cpu", data_num=1000
    )


def augment(image_A, image_B):
    # The dataset may return 6D tensors [B, C, 1, D, H, W] with a spurious
    # leading spatial dim. Squeeze it down to the expected 5D [B, C, D, H, W]
    # before any spatial operations, otherwise grid_sample expects a 4-coord
    # grid (last dim = 4) instead of a 3-coord one (last dim = 3).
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
        # torch.randint_like requires an integer tensor; generate signs explicitly
        signs = torch.randint(0, 2, identity.shape, device=device).float() * 2 - 1
        identity = identity * signs
        identity_list.append(identity)

    identity = torch.cat(identity_list)

    def _warp(image, base_identity):
        noise = torch.randn((image.shape[0], 3, 4), device=device)
        forward = base_identity + 0.05 * noise

        # Always construct an explicit 5-element [N, 1, D, H, W] size for
        # affine_grid. Deriving it from image.shape is fragile: if the dataset
        # adds an extra dimension (e.g. [B, C, 1, D, H, W]) the size becomes
        # 6-element and affine_grid raises NotImplementedError.
        grid_shape = [image.shape[0], 1] + list(image.shape[-3:])
        forward_grid = F.affine_grid(forward, grid_shape, align_corners=False)

        if image.shape[1] > 1:
            # image contains segmentations in channels 1+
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
    write_stats(writer, loss_object, ite, prefix="train/")


def train(
    net,
    optimizer,
    data_loader,
    val_data_loader,
    output_dir,
    steps=200,
    eval_period=-1,
    save_period=-1,
    step_callback=(lambda net: None),
    unwrapped_net=None,
    data_augmenter=None,
):
    """A training function intended for long running experiments, with tensorboard
    logging and model checkpoints. Use for medical registration training.

    Training is step-based: the dataloader is cycled infinitely so an
    "infinite dataloader" dataset never stalls waiting for a new epoch.
    eval_period and save_period are both measured in steps.

    Args:
        output_dir:   Root directory for this training run (checkpoints + logs).
        steps:        Total number of optimiser steps to run.
        eval_period:  Run validation every this many steps  (-1 = never).
        save_period:  Save a checkpoint every this many steps (-1 = never).
    """
    from torch.utils.tensorboard import SummaryWriter

    if unwrapped_net is None:
        unwrapped_net = net

    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    writer = SummaryWriter(
        os.path.join(output_dir, "logs", datetime.now().strftime("%Y%m%d-%H%M%S")),
        flush_secs=30,
    )

    # Manually reset the iterator when exhausted instead of itertools.cycle,
    # which caches every batch in RAM on its first pass — fatal for large datasets.
    def _infinite_loader(loader):
        while True:
            for batch in loader:
                yield batch

    data_iter = _infinite_loader(data_loader)

    for step in tqdm(range(steps), desc="training steps"):
        moving_image, fixed_image = next(data_iter)
        moving_image, fixed_image = moving_image.cuda(), fixed_image.cuda()

        if data_augmenter is not None:
            with torch.no_grad():
                moving_image, fixed_image = data_augmenter(moving_image, fixed_image)

        train_kernel(optimizer, net, moving_image, fixed_image, writer, step)
        step_callback(unwrapped_net)

        if save_period > 0 and step % save_period == 0:
            torch.save(
                optimizer.state_dict(),
                os.path.join(ckpt_dir, f"optimizer_weights_{step}"),
            )
            torch.save(
                unwrapped_net.regis_net.state_dict(),
                os.path.join(ckpt_dir, f"network_weights_{step}"),
            )

        if step % eval_period == 0:
            visualization_moving, visualization_fixed = next(iter(val_data_loader))
            visualization_moving = visualization_moving[:, :1].cuda()
            visualization_fixed = visualization_fixed[:, :1].cuda()

            unwrapped_net.eval()
            with torch.no_grad():
                eval_loss = unwrapped_net(visualization_moving, visualization_fixed)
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
                        (warped[:4, :1] - visualization_fixed[:4, :1].cpu()) + 0.5,
                        0,
                        1,
                    )
                ),
                step,
                dataformats="NCHW",
            )

    # Always save a final checkpoint at the end of training.
    torch.save(
        optimizer.state_dict(),
        os.path.join(ckpt_dir, f"optimizer_weights_{steps}"),
    )
    torch.save(
        unwrapped_net.regis_net.state_dict(),
        os.path.join(ckpt_dir, f"network_weights_{steps}"),
    )


def _load_checkpoint(path: str):
    """Load a checkpoint with PyTorch 2.6-compatible settings."""
    # weights_only=False is required for legacy state-dict pickles.
    # Switch to weights_only=True (and torch.save with a safe serializer)
    # once all checkpoints have been re-saved under PyTorch 2.x.
    return torch.load(path, map_location="cpu", weights_only=False)


def train_two_stage(
    input_shape,
    data_loader,
    val_data_loader,
    output_dir,
    GPUS,
    steps,
    eval_period,
    save_period,
    resume_from,
):
    net = make_network(input_shape, include_last_step=False)

    torch.cuda.set_device(device_ids[0])
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    # ── Stage 1 ──────────────────────────────────────────────────────────────
    if resume_from:
        print("Resume from:", resume_from)
        net.regis_net.load_state_dict(_load_checkpoint(resume_from))

    if GPUS == 1:
        net_par = net.cuda()
    else:
        net_par = torch.nn.DataParallel(
            net, device_ids=device_ids, output_device=device_ids[0]
        ).cuda()

    optimizer = torch.optim.Adam(net_par.parameters(), lr=0.00005)

    if resume_from:
        opt_ckpt = resume_from.replace("network_weights_", "optimizer_weights_")
        optimizer.load_state_dict(_load_checkpoint(opt_ckpt))

    net_par.train()
    print("Starting Stage 1 training.")

    stage1_dir = os.path.join(output_dir, "stage1") + "/"
    os.makedirs(os.path.join(stage1_dir, "checkpoints"), exist_ok=True)

    train(
        net_par,
        optimizer,
        data_loader,
        val_data_loader,
        output_dir=stage1_dir,
        unwrapped_net=net,
        steps=steps[0],
        eval_period=eval_period,
        save_period=save_period,
        data_augmenter=augment,
    )

    stage1_final = os.path.join(stage1_dir, "checkpoints", "Step_1_final.trch")
    torch.save(net.regis_net.state_dict(), stage1_final)
    print(f"Stage 1 complete. Weights saved to {stage1_final}")

    # ── Stage 2 ──────────────────────────────────────────────────────────────
    net_2 = make_network(input_shape, include_last_step=True)
    net_2.regis_net.netPhi.load_state_dict(net.regis_net.state_dict())

    del net, net_par, optimizer

    if GPUS == 1:
        net_2_par = net_2.cuda()
    else:
        net_2_par = torch.nn.DataParallel(
            net_2, device_ids=device_ids, output_device=device_ids[0]
        ).cuda()

    optimizer = torch.optim.Adam(net_2_par.parameters(), lr=0.00005)
    net_2_par.train()
    print("Starting Stage 2 training.")

    stage2_dir = os.path.join(output_dir, "stage2") + "/"
    os.makedirs(os.path.join(stage2_dir, "checkpoints"), exist_ok=True)

    train(
        net_2_par,
        optimizer,
        data_loader,
        val_data_loader,
        output_dir=stage2_dir,
        unwrapped_net=net_2,
        steps=steps[1],
        eval_period=eval_period,
        save_period=save_period,
        data_augmenter=augment,
    )

    stage2_final = os.path.join(stage2_dir, "checkpoints", "Step_2_final.trch")
    torch.save(net_2.regis_net.state_dict(), stage2_final)
    print(f"Stage 2 complete. Weights saved to {stage2_final}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume_from", required=False, default="")
    args = parser.parse_args()

    output_dir = make_output_dir(EXP_DIR)
    print(f"Output directory: {output_dir}")

    train_dataset = get_train_dataset()
    val_dataset = get_val_dataset()

    dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE * GPUS,
        shuffle=True,
        num_workers=16,
        drop_last=True,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=16,
        drop_last=True,
    )
    print("Finished data loading.")

    train_two_stage(
        input_shape,
        dataloader,
        val_dataloader,
        output_dir=output_dir,
        GPUS=GPUS,
        steps=[10000, 2000],
        eval_period=1000,
        save_period=1000,
        resume_from=args.resume_from,
    )