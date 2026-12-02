import torch

from fairseq.optim import FairseqOptimizer, register_optimizer

from dadaptation import DAdaptAdam

@register_optimizer("dadapt_adam")
class FairseqDAdaptAdam(FairseqOptimizer):
    def __init__(self, cfg, params):
        super().__init__(cfg)
        self._optimizer = DAdaptAdam(params, **self.optimizer_config)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--dadapt-betas", default="(0.9, 0.98)", metavar="B", help="betas para o D-Adapt Adam (padrão do artigo: 0.9, 0.98)")
        parser.add_argument("--dadapt-eps", type=float, default=1e-8, metavar="D", help="epsilon do D-Adapt Adam")
        parser.add_argument("--weight-decay", "--wd", type=float, default=0.0, metavar="WD", help="weight decay")
        parser.add_argument("--dadapt-decouple", action="store_true", help="weight decay desacoplado")
        parser.add_argument("--dadapt-d0", type=float, default=1e-6, metavar="D0", help="estimativa inicial de D (padrão do artigo: 1e-6)")

    @property
    def optimizer_config(self):
        lr = self.cfg.lr[0] if isinstance(self.cfg.lr, (list, tuple)) else self.cfg.lr
        return {"lr": lr, "betas": eval(self.cfg.dadapt_betas), "eps": self.cfg.dadapt_eps, "weight_decay": self.cfg.weight_decay, "decouple": self.cfg.dadapt_decouple, "d0": self.cfg.dadapt_d0}

    @property
    def supports_flat_params(self):
        return True
