"""
Instalação dos pacotes:
    pip install numpy torch dadaptation
    pip install torchvision

Uso no terminal:
    Experimento completo: nohup python -u cifar100_experiment.py > cifar100_completo.log 2>&1 &
    Teste rápido: nohup python -u cifar100_experiment.py --epochs 2 --seeds 1 --outdir ./teste_cifar100 > cifar100_teste_rapido.log 2>&1 &
"""

import argparse, os, time

import numpy as np
import torch
import torch.nn as nn

import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F

from dadaptation import DAdaptSGD

def get_dataloaders(batch_size, data_dir="./data_cifar100", num_workers=2):
    normalize = transforms.Normalize((0.5074, 0.4867, 0.4411), (0.2011, 0.1987, 0.2025))  # Tabela 4: z-score com média e desvio do CIFAR-100

    # borda com reflect, como na Tabela 4
    transform_train = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
                                          transforms.ToTensor(), normalize])
    transform_test = transforms.Compose([transforms.ToTensor(), normalize])

    train_set = torchvision.datasets.CIFAR100(root=data_dir, train=True, download=True, transform=transform_train)
    test_set = torchvision.datasets.CIFAR100(root=data_dir, train=False, download=True, transform=transform_test)

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                               pin_memory=True, drop_last=False)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=256, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, test_loader

class DenseLayer(nn.Module):
    def __init__(self, in_channels, growth_rate, bn_size=4, drop_rate=0.0):
        super().__init__()
        inter_channels = bn_size * growth_rate

        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False)

        self.bn2 = nn.BatchNorm2d(inter_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(inter_channels, growth_rate, kernel_size=3, padding=1, bias=False)

        self.drop_rate = drop_rate

    def forward(self, x):
        out = self.conv1(self.relu1(self.bn1(x)))
        out = self.conv2(self.relu2(self.bn2(out)))
        if self.drop_rate > 0:
            out = F.dropout(out, p=self.drop_rate, training=self.training)
        return torch.cat([x, out], dim=1)

class DenseBlock(nn.Sequential):
    def __init__(self, num_layers, in_channels, growth_rate, bn_size=4, drop_rate=0.0):
        layers = [DenseLayer(in_channels + i * growth_rate, growth_rate, bn_size, drop_rate) for i in range(num_layers)]
        super().__init__(*layers)

class Transition(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.conv(self.relu(self.bn(x))))

class DenseNet(nn.Module):
    def __init__(self, growth_rate=12, block_config=(6, 12, 24, 16), num_init_features=24, bn_size=4, compression=0.5,
                 drop_rate=0.0, num_classes=100):
        super().__init__()
        self.stem = nn.Conv2d(3, num_init_features, kernel_size=3, stride=1, padding=1, bias=False)

        channels = num_init_features
        blocks = []
        for i, num_layers in enumerate(block_config):
            blocks.append(DenseBlock(num_layers, channels, growth_rate, bn_size, drop_rate))
            channels += num_layers * growth_rate
            if i != len(block_config) - 1:
                out_channels = int(channels * compression)
                blocks.append(Transition(channels, out_channels))
                channels = out_channels
        self.features = nn.Sequential(*blocks)

        self.bn_final = nn.BatchNorm2d(channels)
        self.relu_final = nn.ReLU(inplace=True)
        self.classifier = nn.Linear(channels, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = self.stem(x)
        out = self.features(out)
        out = self.relu_final(self.bn_final(out))
        out = F.adaptive_avg_pool2d(out, 1)
        out = torch.flatten(out, 1)
        return self.classifier(out)

def make_optimizer(kind, params, lr, momentum, weight_decay, d0=1e-6):
    if kind == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, dampening=momentum, weight_decay=weight_decay)
    return DAdaptSGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay, d0=d0)

def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            out = model(xb)
            correct += (out.argmax(dim=1) == yb).sum().item()
            total += xb.size(0)
    return 100.0 * correct / total

def train_one_run(optimizer_kind, lr, epochs, batch_size, device, seed, data_dir,
                  momentum=0.9, weight_decay=0.0002, d0=1e-6, num_workers=2, log_prefix=""):
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader, test_loader = get_dataloaders(batch_size, data_dir, num_workers)  # depois da semente, p/ o shuffle depender dela

    model = DenseNet(growth_rate=12, block_config=(6, 12, 24, 16), num_classes=100).to(device)
    optimizer = make_optimizer(optimizer_kind, model.parameters(), lr, momentum, weight_decay, d0=d0)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[150, 225], gamma=0.1)  # épocas 150 e 225
    criterion = nn.CrossEntropyLoss()

    loss_curve, train_curve, test_curve = [], [], []
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        running_loss, running_correct, running_total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            running_correct += (out.argmax(dim=1) == yb).sum().item()
            running_total += xb.size(0)
        scheduler.step()

        train_loss = running_loss / running_total
        train_acc = 100.0 * running_correct / running_total
        test_acc = evaluate(model, test_loader, device)
        loss_curve.append(train_loss)
        train_curve.append(train_acc)
        test_curve.append(test_acc)

        print(f"{log_prefix}, época {epoch+1}: perda {train_loss:.4f}, treino {train_acc:.2f}%, teste {test_acc:.2f}% ({time.time()-t0:.0f} s)")

    if optimizer_kind == "dadapt_sgd":
        final_lr = optimizer.param_groups[0]["d"] * lr
    else:
        final_lr = lr
    return loss_curve, train_curve, test_curve, final_lr

CKPT_KEYS = ["baseline_test", "dadapt_test", "baseline_train", "dadapt_train", "baseline_loss", "dadapt_loss", "dadapt_final_lr"]

def load_checkpoint(checkpoint_path, epochs):
    completed = {}
    if os.path.exists(checkpoint_path):
        ckpt = np.load(checkpoint_path)
        n_done = int(ckpt["n_seeds_done"])
        assert len(ckpt["seed0_baseline_test"]) == epochs, "checkpoint com outro número de épocas"  # evita juntar com o teste rápido
        for s in range(n_done):
            completed[s] = {}
            for key in CKPT_KEYS:
                completed[s][key] = ckpt[f"seed{s}_{key}"]
        print(f"checkpoint: {n_done} sementes já feitas")
    return completed

def save_checkpoint(checkpoint_path, completed):
    data = {"n_seeds_done": len(completed)}
    for s, d in completed.items():
        for key, val in d.items():
            data[f"seed{s}_{key}"] = np.array(val)
    tmp_path = checkpoint_path.replace(".npz", ".tmp.npz")
    np.savez(tmp_path, **data)
    os.replace(tmp_path, checkpoint_path)

def run_comparison(baseline_lr, epochs, batch_size, n_seeds, device, data_dir, momentum, weight_decay, num_workers, checkpoint_path):
    completed = load_checkpoint(checkpoint_path, epochs)

    for seed in range(n_seeds):
        if seed in completed:
            continue
        base_loss, base_train, base_test, _ = train_one_run("sgd", baseline_lr, epochs, batch_size, device, seed, data_dir, momentum, weight_decay,
                                                            num_workers=num_workers, log_prefix=f"semente {seed}, SGD")
        d_loss, d_train, d_test, d_lr = train_one_run("dadapt_sgd", 1.0, epochs, batch_size, device, seed, data_dir, momentum, weight_decay,
                                                      num_workers=num_workers, log_prefix=f"semente {seed}, D-Adapt SGD")

        completed[seed] = {"baseline_test": base_test, "dadapt_test": d_test, "baseline_train": base_train, "dadapt_train": d_train,
                           "baseline_loss": base_loss, "dadapt_loss": d_loss, "dadapt_final_lr": d_lr}
        save_checkpoint(checkpoint_path, completed)
        print(f"semente {seed}: SGD {base_test[-1]:.2f}%, D-Adapt SGD {d_test[-1]:.2f}%")

    seeds = range(n_seeds)
    return {
        "baseline_test_curves": np.array([completed[s]["baseline_test"] for s in seeds]),
        "dadapt_test_curves": np.array([completed[s]["dadapt_test"] for s in seeds]),
        "baseline_train_curves": np.array([completed[s]["baseline_train"] for s in seeds]),
        "dadapt_train_curves": np.array([completed[s]["dadapt_train"] for s in seeds]),
        "baseline_train_loss_curves": np.array([completed[s]["baseline_loss"] for s in seeds]),
        "dadapt_train_loss_curves": np.array([completed[s]["dadapt_loss"] for s in seeds]),
        "dadapt_final_lrs": np.array([completed[s]["dadapt_final_lr"] for s in seeds]),
        "baseline_lr": baseline_lr,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--outdir", default="./results_cifar100")
    args = parser.parse_args()

    args.baseline_lr = 0.05  # Tabela 4
    args.batch_size = 64
    args.momentum = 0.9
    args.weight_decay = 0.0002
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.data_dir = "./data_cifar100"
    args.num_workers = 2
    checkpoint_path = os.path.join(args.outdir, "checkpoint_cifar100.npz")
    os.makedirs(args.outdir, exist_ok=True)
    print(f"dispositivo: {args.device}, épocas: {args.epochs}, sementes: {args.seeds}")

    results = run_comparison(args.baseline_lr, args.epochs, args.batch_size, args.seeds, args.device, args.data_dir,
                             args.momentum, args.weight_decay, args.num_workers, checkpoint_path)

    outpath = os.path.join(args.outdir, "raw_results_cifar100.npz")
    np.savez(outpath, **results)
    print(f"\nsalvo em {outpath}")

if __name__ == "__main__":
    main()