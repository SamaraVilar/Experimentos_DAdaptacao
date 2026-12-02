"""
Instalação dos pacotes:
    pip install numpy torch dadaptation
    pip install torchvision

Uso no terminal:
    Experimento completo: nohup python -u cifar10_experiment.py > cifar10_completo.log 2>&1 &
    Teste rápido: nohup python -u cifar10_experiment.py --epochs 2 --seeds 1 --outdir ./teste_cifar10 > cifar10_teste_rapido.log 2>&1 &
"""

import argparse, os, time

import numpy as np
import torch
import torch.nn as nn

import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F

from dadaptation import DAdaptSGD

def get_dataloaders(batch_size, data_dir="./data_cifar10", num_workers=2):
    normalize = transforms.Normalize((0.5, 0.5, 0.5), (1.0, 1.0, 1.0))  # Tabela 3: só centraliza em 0.5

    # flip antes do crop, na ordem do artigo
    transform_train = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, padding=4),
                                          transforms.ToTensor(), normalize])
    transform_test = transforms.Compose([transforms.ToTensor(), normalize])

    train_set = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform_train)
    test_set = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform_test)

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                               pin_memory=True, drop_last=False)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=256, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, test_loader

class BasicBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride, drop_rate=0.0):
        super().__init__()

        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)

        self.drop_rate = drop_rate
        self.equal_in_out = (in_planes == out_planes)
        self.conv_shortcut = None

        if not self.equal_in_out:
            self.conv_shortcut = nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False)

    def forward(self, x):
        if self.equal_in_out:
            act = self.relu1(self.bn1(x))
            out = self.relu2(self.bn2(self.conv1(act)))
            if self.drop_rate > 0:
                out = F.dropout(out, p=self.drop_rate, training=self.training)
            out = self.conv2(out)
            return x + out
        else:
            act = self.relu1(self.bn1(x))
            out = self.relu2(self.bn2(self.conv1(act)))
            if self.drop_rate > 0:
                out = F.dropout(out, p=self.drop_rate, training=self.training)
            out = self.conv2(out)
            return self.conv_shortcut(act) + out

class NetworkBlock(nn.Module):
    def __init__(self, nb_layers, in_planes, out_planes, stride, drop_rate=0.0):
        super().__init__()
        layers = []
        for i in range(nb_layers):
            layers.append(BasicBlock(in_planes if i == 0 else out_planes, out_planes, stride if i == 0 else 1, drop_rate))
        self.layer = nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)

class WideResNet(nn.Module):
    def __init__(self, depth=16, widen_factor=8, num_classes=10, drop_rate=0.0):
        super().__init__()
        n_channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6

        self.conv1 = nn.Conv2d(3, n_channels[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.block1 = NetworkBlock(n, n_channels[0], n_channels[1], 1, drop_rate)
        self.block2 = NetworkBlock(n, n_channels[1], n_channels[2], 2, drop_rate)
        self.block3 = NetworkBlock(n, n_channels[2], n_channels[3], 2, drop_rate)
        self.bn1 = nn.BatchNorm2d(n_channels[3])
        self.relu = nn.ReLU(inplace=True)
        self.fc = nn.Linear(n_channels[3], num_classes)
        self.n_channels = n_channels[3]

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.relu(self.bn1(out))
        out = F.avg_pool2d(out, 8)
        out = out.view(-1, self.n_channels)
        return self.fc(out)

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
                  momentum=0.9, weight_decay=0.0001, d0=1e-6, num_workers=2, log_prefix=""):
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader, test_loader = get_dataloaders(batch_size, data_dir, num_workers)  # depois da semente, p/ o shuffle depender dela

    model = WideResNet(depth=16, widen_factor=8, num_classes=10).to(device)
    optimizer = make_optimizer(optimizer_kind, model.parameters(), lr, momentum, weight_decay, d0=d0)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[150, 225], gamma=0.1)  # divide por 10 nas épocas 150 e 225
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
        assert len(ckpt["seed0_baseline_test"]) == epochs, "checkpoint com outro número de épocas"  # não misturar com o teste rápido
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
    parser.add_argument("--outdir", default="./results_cifar10")
    args = parser.parse_args()

    args.baseline_lr = 0.1  # Tabela 3 do apêndice D
    args.batch_size = 128
    args.momentum = 0.9
    args.weight_decay = 0.0001
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.data_dir = "./data_cifar10"
    args.num_workers = 2
    checkpoint_path = os.path.join(args.outdir, "checkpoint_cifar10.npz")
    os.makedirs(args.outdir, exist_ok=True)
    print(f"dispositivo: {args.device}, épocas: {args.epochs}, sementes: {args.seeds}")

    results = run_comparison(args.baseline_lr, args.epochs, args.batch_size, args.seeds, args.device, args.data_dir,
                             args.momentum, args.weight_decay, args.num_workers, checkpoint_path)

    outpath = os.path.join(args.outdir, "raw_results_cifar10.npz")
    np.savez(outpath, **results)
    print(f"\nsalvo em {outpath}")

if __name__ == "__main__":
    main()