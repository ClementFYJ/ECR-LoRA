"""Protocol-valid streaming summaries for observed-candidate fallback.

Each stage summary is generated while that stage's current-task images are
still available.  Only fixed-dimensional verifier observations and the
candidate-vs-allscan event are retained; no image, token or backbone feature
is stored.  A label-blind reservoir bounds memory independently of sequence
length.
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.posthoc_crur_router import build_teacher_cache
from tools.posthoc_selective_core_evidence_fallback import core_router_logits
from tools.posthoc_selective_residual_fallback import speculative_observations


SUMMARY_KEYS = (
    "features",
    "labels",
    "targets",
    "stage_ids",
    "candidate_predictions",
    "teacher_predictions",
)


def atomic_torch_save(payload, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(".{}.tmp-{}".format(output.name, os.getpid()))
    try:
        torch.save(payload, temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def stage_summary_from_teacher_cache(
    cache,
    stage_id,
    source="max_prob",
    topk=5,
    compact_width=5,
):
    """Discard a teacher cache down to the fixed-dimensional safe summary."""
    task_count = int(cache["utilities"].size(1))
    router_logits = core_router_logits(cache, task_count, source)
    observations = speculative_observations(
        router_logits,
        cache["task_scores"],
        cache["teacher_predictions"],
        int(topk),
        feature_mode="compact",
        compact_dimension_topk=int(compact_width),
    )
    sample_count = int(cache["targets"].numel())
    features = observations["features"].detach().float().cpu()
    expected_dimension = 9 + 2 * int(compact_width)
    if features.shape != (sample_count, expected_dimension):
        raise RuntimeError(
            "stream summary has shape {}, expected ({}, {})".format(
                tuple(features.shape), sample_count, expected_dimension
            )
        )
    return {
        "features": features,
        "labels": observations["labels"].detach().to(torch.uint8).cpu(),
        "targets": cache["targets"].detach().to(torch.long).cpu(),
        "stage_ids": torch.full(
            (sample_count,), int(stage_id), dtype=torch.int16
        ),
        "candidate_predictions": observations["candidate_predictions"]
        .detach()
        .to(torch.long)
        .cpu(),
        "teacher_predictions": cache["teacher_predictions"]
        .detach()
        .to(torch.long)
        .cpu(),
        "metadata": {
            "stage_id": int(stage_id),
            "task_count": task_count,
            "source": str(source),
            "topk": int(topk),
            "compact_width": int(compact_width),
            "feature_dimension": expected_dimension,
            "sample_count": sample_count,
            "teacher_accuracy_on_current_task": float(cache["teacher_accuracy"]),
            "candidate_match_on_current_task": float(
                observations["labels"].float().mean().item() * 100.0
            ),
        },
    }


def _tensor_payload_bytes(payload):
    return int(
        sum(
            value.numel() * value.element_size()
            for key, value in payload.items()
            if key in SUMMARY_KEYS and torch.is_tensor(value)
        )
    )


class FixedCapacitySummaryReservoir:
    """Algorithm-R reservoir whose replacement never reads outcome labels."""

    def __init__(self, capacity=6000, seed=0):
        capacity = int(capacity)
        if capacity <= 0:
            raise ValueError("summary reservoir capacity must be positive")
        self.capacity = capacity
        self.seen = 0
        self._rows = []
        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(int(seed) * 104729 + 37)

    def update(self, summary):
        lengths = {
            int(summary[key].size(0)) for key in SUMMARY_KEYS
        }
        if len(lengths) != 1:
            raise ValueError("stream summary tensors have inconsistent lengths")
        sample_count = lengths.pop()
        for index in range(sample_count):
            row = {
                key: summary[key][index].detach().cpu().clone()
                for key in SUMMARY_KEYS
            }
            self.seen += 1
            if len(self._rows) < self.capacity:
                self._rows.append(row)
                continue
            replacement = int(
                torch.randint(
                    0,
                    self.seen,
                    (1,),
                    generator=self._generator,
                ).item()
            )
            if replacement < self.capacity:
                self._rows[replacement] = row

    def state_dict(self):
        if not self._rows:
            raise RuntimeError("cannot serialize an empty summary reservoir")
        payload = {
            key: torch.stack([row[key] for row in self._rows], dim=0)
            for key in SUMMARY_KEYS
        }
        payload["metadata"] = {
            "capacity": int(self.capacity),
            "samples_seen": int(self.seen),
            "samples_stored": int(len(self._rows)),
            "tensor_bytes": _tensor_payload_bytes(payload),
        }
        return payload


@torch.no_grad()
def collect_current_task_stage_summary(data_manager, model, args, stage_id):
    """Collect one post-merge stage using only its current-task train split."""
    from tools.posthoc_care_residual_routing import _active_network

    stage_id = int(stage_id)
    task_count = stage_id + 1
    if stage_id == 0:
        class_start = 0
        class_end = int(args["init_cls"])
    else:
        class_start = int(args["init_cls"]) + (stage_id - 1) * int(
            args["increment"]
        )
        class_end = class_start + int(args["increment"])
    dataset = data_manager.get_dataset(
        np.arange(class_start, class_end), source="train", mode="test"
    )
    loader = DataLoader(
        dataset,
        batch_size=int(args.get("streaming_summary_batch_size", args["batch_size"])),
        shuffle=False,
        num_workers=int(args.get("streaming_summary_num_workers", 0)),
        pin_memory=True,
    )
    network = _active_network(model)
    cache = build_teacher_cache(
        network,
        loader,
        args,
        task_count,
        beta=float(args.get("streaming_summary_beta", 4.0)),
        include_frozen_base_features=False,
        residual_expert_chunk_size=int(
            args.get("streaming_summary_residual_chunk_size", 1)
        ),
        progress_label="stream-task-{}".format(stage_id),
        progress_every=int(args.get("streaming_summary_progress_every", 0)),
    )
    return stage_summary_from_teacher_cache(
        cache,
        stage_id=stage_id,
        source=str(args.get("streaming_summary_source", "max_prob")),
        topk=int(args.get("streaming_summary_topk", 5)),
        compact_width=int(args.get("streaming_summary_compact_width", 5)),
    )


def run_training_stage_summary_hook(data_manager, model, args, stage_id):
    """Trainer hook with RNG/model-state restoration and atomic publication."""
    if not bool(args.get("streaming_residual_summary", False)):
        return None
    network_obj = getattr(model, "network", None)
    was_training = bool(getattr(network_obj, "training", False))
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    if hasattr(network_obj, "eval"):
        network_obj.eval()
    started = time.perf_counter()
    try:
        summary = collect_current_task_stage_summary(
            data_manager, model, args, int(stage_id)
        )
    finally:
        if was_training and hasattr(network_obj, "train"):
            network_obj.train()
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
    elapsed = float(time.perf_counter() - started)
    summary["metadata"]["elapsed_seconds"] = elapsed
    summary["metadata"]["tensor_bytes"] = _tensor_payload_bytes(summary)
    configured_output = args.get(
        "streaming_summary_out_dir",
        Path(args["logfilename"]) / "streaming_residual_summaries",
    )
    # A single multi-seed config can keep sidecars isolated without changing
    # the default path or requiring one duplicated JSON file per seed.
    output_dir = Path(
        str(configured_output).format(seed=int(args.get("seed", 0)))
    )
    output = output_dir / "task_{}.summary.pt".format(int(stage_id))
    atomic_torch_save(summary, output)
    return output, summary["metadata"]
