import torch
import torch.nn as nn

from models.vit_vanilla_task_lora import Attention_LoRA, _create_vision_transformer


class Net(nn.Module):
    def __init__(self, args):
        super().__init__()
        model_kwargs = dict(
            patch_size=16,
            embed_dim=768,
            depth=12,
            num_heads=12,
            n_tasks=args["sessions"],
            rank=args["rank"],
        )
        self.image_encoder = _create_vision_transformer(args["load"], pretrained=True, **model_kwargs)
        self.class_num = args["init_cls"]
        self.classifier_pool = nn.ModuleList(
            [nn.Linear(768, self.class_num, bias=True) for _ in range(args["sessions"])]
        )
        for module in self.image_encoder.modules():
            if isinstance(module, Attention_LoRA):
                module.init_param()
        self._cur_task = -1

    @property
    def feature_dim(self):
        return self.image_encoder.out_dim

    def update_fc(self, nb_classes):
        self._cur_task += 1

    def encode_task(self, image, task_id):
        features = self.image_encoder(image, task_id=task_id)
        return features[:, 0, :].view(image.size(0), -1)

    def extract_vector(self, image, task=None):
        task_id = self._cur_task if task is None else int(task)
        return self.encode_task(image, task_id)

    def forward(self, image, task_id=None, fc_only=False):
        if fc_only:
            return self._classify_all_heads(image)
        task_id = self._cur_task if task_id is None else int(task_id)
        features = self.encode_task(image, task_id)
        return {
            "logits": self.classifier_pool[task_id](features),
            "features": features,
        }

    def _classify_all_heads(self, features):
        logits = [head(features) for head in self.classifier_pool[: self._cur_task + 1]]
        return torch.cat(logits, dim=1)

    def interface(self, image, task_id=None):
        if task_id is not None:
            features = self.encode_task(image, int(task_id))
            return self._classify_all_heads(features)

        logits = []
        for tid in range(self._cur_task + 1):
            features = self.encode_task(image, tid)
            logits.append(self.classifier_pool[tid](features))
        return torch.cat(logits, dim=1)
