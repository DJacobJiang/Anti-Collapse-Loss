# Proxy coding rate during training

Run the commands below from the repository root.

## Plot the recorded curves

```bash
python -m pip install numpy matplotlib
python proxy_coding_rate/plot.py
```

The script reads [coding_rates.csv](coding_rates.csv) and saves individual plots, the mean curve for each method and a four-panel figure in `proxy_coding_rate/plots/`. This step runs on CPU without the dataset or model weights.

## Run the experiment

The included results use CUB-200-2011, BN-Inception with a 512-dimensional embedding, and seeds 0, 1 and 2. For training, use a Linux environment with Python 3.8 and a CUDA GPU.

```bash
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r proxy_coding_rate/requirements.txt
python -c "import torch; print(torch.hub.get_dir())"
```

Place the ImageNet weights `bn_inception-52deb4733.pth` from [pretrainedmodels](https://github.com/Cadene/pretrained-models.pytorch) in the `checkpoints/` subdirectory of the printed path. Set `--data` to the CUB directory containing `images/`.

```bash
python proxy_coding_rate/train.py --data /path/to/CUB_200_2011
python proxy_coding_rate/plot.py --runs proxy_coding_rate/runs --out proxy_coding_rate/plots/new
```

By default, training runs all three methods for 100 epochs per seed. To run one configuration, use `--seeds 0 --methods ac`. Each run writes `seed<seed>/<method>/epochs.csv` under `--runs`. Use a fresh output directory for repeat runs. The four-panel plot requires all nine complete logs.

## Reading the curves

Each method learns its own proxies. For a given seed, [AntiCo](../criteria/antico.py) (`ac`), [Proxy Anchor](../criteria/oproxy.py) (`pa`) and [PA + NIR](../criteria/nir.py) (`nir`) use the same sequence of mini-batches. Following the [NIR sampling scheme](https://github.com/ExplainableML/NonIsotropicProxyDML), each batch contains 45 class draws with replacement and two images per draw.

Before each update, we measure the coding rate of the normalized proxies for the distinct classes in that batch, with ε = 0.5. Each point averages 65 batches. The last panel averages the three seed values at each epoch.
