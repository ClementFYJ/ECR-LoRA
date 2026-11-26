import logging

import numpy as np
import torch.nn as nn
from torch.nn import functional as F
from tqdm import tqdm

from methods.base import BaseLearner
from models.net_vanilla_task_lora import Net
from utils.toolkit import check_params_consistency, print_trainable_params, tensor2numpy


class VanillaTaskLoRA(BaseLearner):
    """Independent LoRA adapter per task, trained only with current-task CE."""

    def __init__(self, args):
        super().__init__(args)
        self.topk = 1
        self.network = Net(args)

    def _train(self, train_loader):
        self.network.to(self.device)
        self.freeze_network()
        print_trainable_params(self.network)

        encoder_params = self.network.image_encoder.parameters()
        cls_params = [p for p in self.network.classifier_pool.parameters() if p.requires_grad]

        if len(self.multiple_gpus) > 1:
            self.network = nn.DataParallel(self.network, self.multiple_gpus)

        network_params = [
            {"params": encoder_params, "lr": self.lrate, "weight_decay": self.weight_decay},
            {"params": cls_params, "lr": self.fc_lrate, "weight_decay": self.weight_decay},
        ]
        optimizer, scheduler = self.build_optimizer(network_params)
        check_params_consistency(self.network, optimizer)
        self._train_function(train_loader, optimizer, scheduler)

        if len(self.multiple_gpus) > 1:
            self.network = self.network.module

    def _train_function(self, train_loader, optimizer, scheduler):
        prog_bar = tqdm(range(self.epochs))
        for epoch in prog_bar:
            self.network.train()
            losses = 0.0
            correct, total = 0, 0

            for _, inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                mask = (targets >= self.known_classes).nonzero().view(-1)
                inputs = inputs.index_select(0, mask)
                targets = targets.index_select(0, mask) - self.known_classes

                logits = self.network(inputs)["logits"]
                loss = F.cross_entropy(logits, targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                losses += loss.item()
                _, preds = logits.max(dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            if scheduler is not None:
                scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                self.cur_task, epoch + 1, self.epochs, losses / len(train_loader), train_acc
            )
            prog_bar.set_description(info)
        logging.info(info)

    def freeze_network(self):
        target_suffix = f".{self.cur_task}."
        unfrozen_keys = [
            f"classifier_pool.{self.cur_task}.",
            f"lora_A_k{target_suffix}",
            f"lora_A_v{target_suffix}",
            f"lora_B_k{target_suffix}",
            f"lora_B_v{target_suffix}",
        ]
        for name, param in self.network.named_parameters():
            param.requires_grad_(any(key in name for key in unfrozen_keys))
