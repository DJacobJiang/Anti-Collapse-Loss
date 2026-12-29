"""Track the coding rate of the class proxies used in each training batch."""

import argparse
import csv
import os
import random
import ssl
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import parameters

LOSSES = {"ac": "antico", "pa": "oproxy", "nir": "nir"}


def get_options(method, seed, data):
    parser = argparse.ArgumentParser()
    for section in (parameters.basic_training_parameters,
                    parameters.batch_creation_parameters,
                    parameters.batchmining_specific_parameters,
                    parameters.loss_specific_parameters,
                    parameters.nir_parameters):
        section(parser)
    args = """
        --no_train_metrics --dataset cub200 --n_epochs 100 --tau 100 --gamma 0.5
        --arch bninception_frozen_normalize_double --embed_dim 512
        --bs 90 --samples_per_class 2 --kernels 6
        --loss_oproxy_mode anchor --loss_oproxy_pos_alpha 32 --loss_oproxy_neg_alpha 32
        --loss_ac_w_align 0.0035 --antico_w 1 --antico_eps 0.5 --antico_type batch_proxy
        --loss_nir_w_align 0.0075
    """.split()
    opt = parser.parse_args(args + [
        "--seed", str(seed), "--loss", LOSSES[method],
        "--warmup", "1" if method == "nir" else "0", "--source_path", str(data.parent)
    ])
    opt.n_classes = opt.n_test_classes = 100
    opt.pretrained = True
    opt.device = "cuda"
    opt.savename = method
    return opt


class ClassBatches:
    """Sample classes with replacement, then draw two images per class draw."""

    def __init__(self, dataset, opt):
        self.images = dataset.image_dict
        self.classes = list(self.images)
        self.draws = opt.bs // opt.samples_per_class
        self.samples = opt.samples_per_class
        self.batches = len(dataset) // opt.bs

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(len(self)):
            batch = []
            for _ in range(self.draws):
                pool = self.images[random.choice(self.classes)]
                batch.extend(random.choice(pool)[-1] for _ in range(self.samples))
            yield batch


def coding_rate(proxies, epsilon):
    """Compute half the log determinant using the smaller class Gram matrix."""
    import torch

    p = torch.nn.functional.normalize(proxies.double(), dim=-1)
    n, d = p.shape
    identity = torch.eye(n, dtype=p.dtype, device=p.device)
    gram = identity + (d / (n * epsilon)) * (p @ p.T)
    return torch.linalg.cholesky(gram).diagonal().log().sum()


def train(method, seed, args):
    import numpy as np
    import torch
    import criteria
    import datasets
    from utilities import misc

    # The architecture module changes the global HTTPS context on import.
    context = ssl._create_default_https_context
    try:
        import architectures
    finally:
        ssl._create_default_https_context = context

    opt = get_options(method, seed, args.data)
    out = args.runs / f"seed{seed}" / method
    out.mkdir(parents=True, exist_ok=True)
    log = out / "epochs.csv"
    if log.exists():
        raise FileExistsError(f"{log} already exists. Choose a new --runs directory.")

    misc.set_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = architectures.select(opt.arch, opt).cuda()
    dataset = datasets.select(opt.dataset, opt, str(args.data))["training"]
    if len(dataset) != 5864 or len(dataset.avail_classes) != 100:
        raise ValueError("Expected the first 100 CUB classes with 5,864 training images.")
    loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=ClassBatches(dataset, opt), num_workers=opt.kernels,
        pin_memory=True
    )
    groups = [dict(params=model.parameters(), lr=opt.lr, weight_decay=opt.decay)]
    criterion, groups = criteria.select(opt.loss, opt, groups)
    criterion.cuda()
    optimizer = torch.optim.Adam(groups)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, opt.tau, gamma=opt.gamma)
    scaler = torch.cuda.amp.GradScaler()

    with log.open("x", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["epoch", "batches", "batch_cr"])
        for epoch in range(args.epochs):
            # Use the same sequence of class draws across methods for each seed.
            opt.epoch = epoch
            misc.set_seed(opt.n_epochs * seed + epoch)
            model.train()
            criterion.train()
            rates = []
            for labels, batch, _ in loader:
                optimizer.zero_grad(set_to_none=True)
                images = batch["image"].cuda(non_blocking=True)
                features = model(x=images, warmup=epoch < opt.warmup)
                result = criterion(
                    batch=features["embeds"], labels=labels, epoch=epoch, wmup=opt.warmup,
                    avg_batch_features=features["avg_features"], input_batch=images,
                    batch_features=features["features"], f_embed=model.model.last_linear,
                    model=model
                )
                loss = result[0] if method == "ac" else result
                with torch.no_grad():
                    proxies = criterion.proxies[labels.unique()]
                    rates.append(coding_rate(proxies, opt.antico_eps).item())
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            scheduler.step()
            mean = float(np.mean(rates))
            if not np.isfinite(mean):
                raise FloatingPointError(f"Invalid coding rate at epoch {epoch + 1}")
            writer.writerow([epoch + 1, len(rates), mean])
            fp.flush()
            print(f"seed {seed}  {method}  epoch {epoch + 1}  rate {mean:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="CUB directory containing images/")
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--methods", choices=LOSSES, nargs="+", default=list(LOSSES))
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100 or min(args.seeds) < 0:
        parser.error("Use 1 to 100 epochs and nonnegative seeds.")
    args.data = args.data.expanduser().resolve()
    args.runs = args.runs.expanduser().resolve()
    if not (args.data / "images").is_dir():
        parser.error(f"Missing {args.data / 'images'}")

    import torch
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA device.")
    weights = Path(torch.hub.get_dir()) / "checkpoints" / "bn_inception-52deb4733.pth"
    if not weights.is_file():
        parser.error(f"Place the pretrained BN-Inception weights at {weights}")

    os.chdir(ROOT)  # criteria.select discovers loss modules relative to the repository.
    for seed in args.seeds:
        for method in args.methods:
            train(method, seed, args)


if __name__ == "__main__":
    main()
