
import torch
import torch.nn.functional as F

from pytorch3dunet.unet3d.model import get_model
from pytorch3dunet.unet3d.losses import get_loss_criterion  # or define your own
from pytorch3dunet.unet3d.metrics import get_evaluation_metric
from pytorch3dunet.unet3d.utils import create_optimizer
from pytorch3dunet.unet3d.utils import create_lr_scheduler
import pytorch_lightning as pl

from typing import Optional

class Lightning3DUNet(pl.LightningModule):
    """
    PyTorch LightningModule wrapping a 3D U-Net from pytorch3dunet.
    """

    def __init__(
        self,
        model_config: dict,
        loss_config: dict,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        sched_config: Optional[dict] = None,
        val_plot_slice_interval: int = 1,
        optimizer_config: Optional[dict] = None,
        seed: int = 42,
        # lr_scheduler: Optional[dict] = None
    ):
        super().__init__()
        self.save_hyperparameters()

        # 1) Build the 3D U-Net model from the provided config
        #    e.g. model_config might have keys:
        #    {
        #       'name': 'UNet3D', 'in_channels': 1, 'out_channels': 2, ...
        #    }
        self.model = get_model(model_config)
        # self.in_channels = model_config["in_channels"]
        self.out_channels = model_config['model']['out_channels']
        self.optimizer_config = optimizer_config
        self.scheduler_config = sched_config

        # 2) Define the loss function
        #    Or you can do self.criterion = DiceLoss() if you prefer a custom loss
        #    By default, get_loss_criterion expects a config with e.g. config['loss'] = {'name': 'DiceLoss'}
        #    If you prefer, define self.criterion = <some other function> directly.
        # `loss_config` sometimes arrives as a plain string (e.g. "BCEDiceLoss").
        # Handle both dict and string so we always use the intended 3dunet loss.
        if isinstance(loss_config, dict) and 'name' in loss_config:
            self.criterion = get_loss_criterion({'loss': loss_config})
        elif isinstance(loss_config, str):
            self.criterion = get_loss_criterion({'loss': {'name': loss_config}})
        else:
            # fallback or custom
            self.criterion = torch.nn.CrossEntropyLoss()

        # 3) Optionally define a metric
        # self.eval_criterion = get_evaluation_metric(model_config['eval_metric']['name'])
        self.eval_criterion = get_evaluation_metric({
    'eval_metric': {
        'name': 'DiceCoefficient'
    }
})


        # 4) Save hyperparams for optimizer
        self.seed = seed
        self.learning_rate = lr
        self.weight_decay = weight_decay
        self.sched_config = sched_config

    def forward(self, x, return_logits=False):
        """
        Standard forward. The 3D-UNet from pytorch3dunet returns either a single output or (out, logits).
        In the typical implementation, we do: output = self.model(x), so we get probabilities or logits
        depending on the final activation in the model.
        """
        if return_logits:
        # We want the model's final activation and the raw logits
            out, logits = self.model(x, return_logits=True)  # <--- if your underlying model supports it
            return out, logits
        else:
        # If your underlying model doesn't provide separate logits, you need your own approach:
        # e.g. out, logits = self.model.forward_logits(x)
        # For now, just do:
            out = self.model(x)
            return out

#     def configure_optimizers(self):
#         """
#         Use your old create_optimizer function for maximum flexibility.
#         Also optionally use create_lr_scheduler if you want a custom scheduler from your old code.
#         """
#         # 1) Create the optimizer
#         if self.optimizer_config is not None:
#             optimizer = create_optimizer(self.optimizer_config, self)
#             # ^ 'self' acts as the model. Inside create_optimizer(...) do 'model.parameters()'
#         else:
#             # fallback to something simple
#             optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)

#         # 2) Optionally create a scheduler if needed
#         if self.lr_scheduler is not None:
#             scheduler = create_lr_scheduler(self.lr_scheduler, optimizer)
#             return {
#     "optimizer": optimizer,
#     "lr_scheduler": scheduler,
#     "monitor": "val/dice"
# }
#         else:
#             return {
#     "optimizer": optimizer,

# }


    def training_step(self, batch, batch_idx):
        """
        Expects `batch` to contain:
            batch["data"] -> shape [B, C, D, H, W]
            batch["label"] -> shape [B, C, D, H, W]
        or possibly [B, 1, D, H, W].
        """
        inputs = batch["data"]
        targets = batch["label"]
        batch_size = inputs.size(0)
        # The pytorch3dunet 3D UNet by default returns (output) or (output, logits).
        # Usually final activation is already inside. If we want logits for the loss,
        # we can call self.model(..., return_logits=True).
        output, logits = self.model(inputs, return_logits=True)
        

        loss = self.criterion(logits, targets)

        # (Optional) track training dice or other metrics
        with torch.no_grad():
            train_metric_val = self.eval_criterion(output, targets)
            target_pos_frac = (targets > 0).float().mean()
            output_mean = output.mean()

        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("train/dice", train_metric_val, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("train/target_pos_frac", target_pos_frac, on_step=False, on_epoch=True, prog_bar=False, batch_size=batch_size)
        self.log("train/output_mean", output_mean, on_step=False, on_epoch=True, prog_bar=False, batch_size=batch_size)

        return loss

    def validation_step(self, batch, batch_idx):
        inputs = batch["data"]
        targets = batch["label"]
        batch_size = inputs.size(0)
        output, logits = self.model(inputs, return_logits=True)
        loss = self.criterion(logits, targets)

        # Evaluate dice or other metric
        val_metric_val = self.eval_criterion(output, targets)
        with torch.no_grad():
            target_pos_frac = (targets > 0).float().mean()
            output_mean = output.mean()

        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("val/dice", val_metric_val, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("val/target_pos_frac", target_pos_frac, on_step=False, on_epoch=True, prog_bar=False, batch_size=batch_size)
        self.log("val/output_mean", output_mean, on_step=False, on_epoch=True, prog_bar=False, batch_size=batch_size)
        return loss

    def test_step(self, batch, batch_idx):
        inputs = batch["data"]
        targets = batch["label"]
        batch_size = inputs.size(0)
        output, logits = self.model(inputs, return_logits=True)
        loss = self.criterion(logits, targets)

        # Evaluate dice or other metric
        test_metric_val = self.eval_criterion(output, targets)

        self.log("test/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("test/dice", test_metric_val, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        return loss

    def configure_optimizers(self):
        """
        Return an optimizer (and optionally a scheduler).
        """
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        if self.sched_config is not None:
            # example: {'scheduler': 'StepLR', 'step_size':10, 'gamma':0.1}
            #  or use torch.optim.lr_scheduler.ReduceLROnPlateau, etc.
            name = self.sched_config.get("scheduler", None)
            if name == "StepLR":
                scheduler = torch.optim.lr_scheduler.StepLR(
                    optimizer,
                    step_size=self.sched_config.get("step_size", 10),
                    gamma=self.sched_config.get("gamma", 0.1),
                )
                return [optimizer], [scheduler]
            elif name == "ReduceLROnPlateau":
                scheduler = {
                    'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer,
                        mode=self.sched_config.get("mode", "min"),  # 'min' for loss, 'max' for metrics like Dice
                        factor=self.sched_config.get("factor", 0.1),  # Reduce lr by this factor
                        patience=self.sched_config.get("patience", 8),  # Epochs to wait before reducing
                        verbose=True  # Print lr updates
                    ),
                    'monitor': self.sched_config.get("monitor", "val/loss"),  # Metric to monitor
                    'interval': 'epoch',  # Check every epoch
                    'frequency': 1  # Update frequency
                }
                return [optimizer], [scheduler]
            # Add more logic if you have other schedulers
            # ...
        return optimizer
