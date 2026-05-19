import pathlib
import os
from typing import List, Dict, Any

import torchvision.transforms.functional as tvF
from torchvision.transforms import (
    Compose,
    Resize,
    CenterCrop,
    ToTensor,
    Normalize,
    InterpolationMode,
)

import torch
import torch.nn.functional as nnF
import logging
import time
import sys
from sklearn.mixture import GaussianMixture
from tqdm import tqdm
import numpy as np
import json
import copy
import random


dir_path = os.path.dirname(os.path.dirname(__file__))
base_path = pathlib.Path(dir_path)
device = torch.device("cuda")


def generate_randomized_fiq_caption(flattened_captions: List[str]) -> List[str]:
    """
    Randomize the two FashionIQ captions in four ways:
    1. cap1 and cap2
    2. cap2 and cap1
    3. cap1 only
    4. cap2 only
    """
    captions = []
    for i in range(0, len(flattened_captions), 2):
        random_num = random.random()
        cap1 = flattened_captions[i].strip(".?, ").capitalize()
        cap2 = flattened_captions[i + 1].strip(".?, ")

        if random_num < 0.25:
            captions.append(f"{cap1} and {cap2}")
        elif 0.25 < random_num < 0.5:
            captions.append(f"{cap2.capitalize()} and {flattened_captions[i].strip('.?, ')}")
        elif 0.5 < random_num < 0.75:
            captions.append(f"{cap1}")
        else:
            captions.append(f"{cap2.capitalize()}")

    return captions


def set_device(i):
    global device
    if torch.cuda.is_available():
        torch.cuda.set_device(f"cuda:{i}")
        device = torch.device(f"cuda:{i}")
    else:
        device = torch.device("cpu")


# --------------------------
# Original TME-compatible losses
# --------------------------
def get_closs(i2t, target, loss_name=None):
    loss = torch.tensor(0.0, device=i2t.device)
    bs = i2t.shape[0]

    if bs == 0:
        return loss

    if loss_name == "None" or loss_name is None:
        return loss

    if loss_name == "RCL":
        mask = torch.ones_like(i2t).float().to(i2t.device)
        mask[torch.arange(bs, device=i2t.device), target] = 0.0
        loss = -((1.0 - i2t).log() * mask).sum() / bs
        return loss

    if loss_name == "infoNCE":
        mask = torch.zeros_like(i2t).float().to(i2t.device)
        mask[torch.arange(bs, device=i2t.device), target] = 1.0
        loss = -(i2t.log() * mask).sum() / bs
        return loss

    raise ValueError("loss name is invalid")


def get_aloss(left, right, loss_name=None):
    bs = left.shape[0]
    loss = torch.tensor(0.0, device=left.device)

    mse_criterion = torch.nn.MSELoss()
    sml1_criterion = torch.nn.SmoothL1Loss()

    if bs == 0:
        return loss

    if loss_name is None or loss_name == "None":
        return loss

    if loss_name == "MSE":
        return mse_criterion(left, right)

    if loss_name == "SmoothL1":
        return sml1_criterion(left, right)

    raise ValueError("loss name is invalid")


def robust_mse(left, right, labels, pn_loss):
    """
    Kept for compatibility with the modified Qformer.py in TME.
    The new DR-TME model no longer actively uses the PTE branch.
    """
    clean_mask = labels.to(bool)
    noise_mask = ~clean_mask

    ploss = get_aloss(left[clean_mask], right[clean_mask], pn_loss["positive_align_loss"])
    nloss = get_aloss(left[noise_mask], right[noise_mask], pn_loss["negative_align_loss"])

    trade_off = pn_loss["trade_off_align"]
    loss_dca = trade_off * ploss + (1.0 - trade_off) * nloss

    return loss_dca


# --------------------------
# New DR-TME losses
# --------------------------
def weighted_info_nce(scores, sample_weight=None, temperature=None, eps=1e-7):
    """
    Weighted InfoNCE for uncertainty-aware contrastive learning.

    scores:
        [B, B] query-target score matrix.
    sample_weight:
        [B] reliability weight for each positive triplet.
    temperature:
        learnable scalar temperature.
    """
    if scores.ndim != 2:
        raise ValueError(f"scores should be [B, B], but got shape {scores.shape}")

    bs = scores.shape[0]
    target = torch.arange(bs, device=scores.device)

    if temperature is None:
        temp = torch.tensor(0.07, device=scores.device)
    else:
        temp = temperature.clamp_min(1e-2)

    logits = scores / temp
    loss_vec = nnF.cross_entropy(logits, target, reduction="none")

    if sample_weight is None:
        return loss_vec.mean()

    weight = sample_weight.detach().float().to(scores.device)
    weight = weight.clamp(min=eps)

    return (loss_vec * weight).sum() / weight.sum().clamp_min(eps)


def reliability_bce_loss(pred_logit, target_rel):
    """
    AMP-safe reliability supervision.

    pred_logit:
        raw logits before sigmoid, shape [B]
    target_rel:
        soft clean probability from GMM, shape [B], value in [0, 1]

    Use binary_cross_entropy_with_logits instead of
    sigmoid + binary_cross_entropy, because BCELoss is unsafe under autocast.
    """
    target = target_rel.float().clamp(0.0, 1.0)
    pred_logit = pred_logit.float()
    return nnF.binary_cross_entropy_with_logits(pred_logit, target)


def kappa_calibration_loss(
    kappa,
    clean_prob,
    margin=None,
    kappa_min=1.0,
    kappa_max=25.0,
):
    """
    Calibrate kappa to triplet reliability.

    kappa_norm should be higher when:
    1. GMM clean probability is higher.
    2. Positive-vs-hardest-negative margin is larger.
    """
    denom = max(kappa_max - kappa_min, 1e-6)
    kappa_norm = ((kappa - kappa_min) / denom).clamp(0.0, 1.0)

    target = clean_prob.float().detach().clamp(0.0, 1.0)

    if margin is not None:
        margin_conf = torch.sigmoid(margin.detach() / 0.1)
        target = 0.5 * target + 0.5 * margin_conf

    return nnF.smooth_l1_loss(kappa_norm, target)


def token_entropy_loss(token_weights, eps=1e-8):
    """
    Encourage sparse text-guided token selection.
    Smaller entropy means the model focuses on fewer relevant visual tokens.
    """
    if token_weights is None:
        return torch.tensor(0.0)

    p = token_weights.clamp_min(eps)
    entropy = -(p * p.log()).sum(dim=1)

    norm = np.log(max(token_weights.shape[1], 2))
    entropy = entropy / norm

    return entropy.mean()


# --------------------------
# Image transforms
# --------------------------
class TargetPad:
    """
    Pad the image if its aspect ratio is above a target ratio.
    """

    def __init__(self, target_ratio: float, size: int):
        self.size = size
        self.target_ratio = target_ratio

    def __call__(self, image):
        w, h = image.size
        actual_ratio = max(w, h) / min(w, h)

        if actual_ratio < self.target_ratio:
            return image

        scaled_max_wh = max(w, h) / self.target_ratio

        hp = max(int((scaled_max_wh - w) / 2), 0)
        vp = max(int((scaled_max_wh - h) / 2), 0)

        padding = [hp, vp, hp, vp]
        return tvF.pad(image, padding, 0, "constant")


def _convert_image_to_rgb(image):
    return image.convert("RGB")


def targetpad_transform(target_ratio: float, dim: int):
    return Compose(
        [
            TargetPad(target_ratio, dim),
            Resize(dim, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(dim),
            _convert_image_to_rgb,
            ToTensor(),
            Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


# --------------------------
# Logging
# --------------------------
def get_log(dataset_name, exp_name):
    if not os.path.exists(base_path / "log_TME"):
        os.mkdir(base_path / "log_TME")

    if not os.path.exists(base_path / "log_TME" / dataset_name):
        os.mkdir(base_path / "log_TME" / dataset_name)

    timestamp = time.strftime("%Y-%m-%d %H_%M_%S", time.localtime(time.time()))

    if exp_name:
        log_folder_path = base_path / "log_TME" / dataset_name / exp_name
    else:
        log_folder_path = base_path / "log_TME" / dataset_name / timestamp

    if not os.path.exists(log_folder_path):
        os.mkdir(log_folder_path)

    log_format = "%(asctime)s: %(message)s"
    logging.basicConfig(
        stream=sys.stdout,
        level=logging.INFO,
        format=log_format,
        datefmt="%m/%d %I:%M:%S %p",
    )

    log_file_path = log_folder_path / "process.log"
    fh = logging.FileHandler(log_file_path)
    fh.setFormatter(logging.Formatter(log_format))
    logging.getLogger().addHandler(fh)

    return log_folder_path, timestamp


def get_log_simple(file_path):
    log_format = "%(asctime)s: %(message)s"
    date_format = "%Y-%m-%d-%H-%M-%S"

    logging.basicConfig(
        stream=sys.stdout,
        level=logging.INFO,
        format=log_format,
        datefmt=date_format,
    )

    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    fh = logging.FileHandler(file_path)
    fh.setFormatter(logging.Formatter(log_format, datefmt=date_format))
    logging.getLogger().addHandler(fh)

    return file_path


# --------------------------
# Params
# --------------------------
class Params:
    bool_initialize = False

    @staticmethod
    def initialize(args):
        global params

        if Params.bool_initialize:
            raise ValueError("params have been initialized.")

        if args is None:
            raise ValueError("params list should not be None")

        print("Initialize params")
        params.set_params(args)
        Params.bool_initialize = True

    def __init__(self):
        pass

    def set_params(self, args):
        # basic params
        self.dataset = args.dataset
        self.method = args.method
        self.noise_ratio = args.noise_ratio
        self.nc_type = args.nc_type
        self.save_training = args.save_training

        # basic setting
        self.backbone = args.backbone
        self.num_workers = args.num_workers
        self.weight_decay = args.weight_decay
        self.lr = args.lr
        self.batch_size = args.batch_size
        self.num_epochs = args.num_epochs
        self.seed = args.seed
        self.shuffle_seed = args.shuffle_seed
        self.timestamp = args.timestamp
        self.debug = args.debug

        # original method setting, kept for compatibility
        self.pn_loss = {}
        self.pn_loss["positive_loss"] = args.positive_loss
        self.pn_loss["negative_loss"] = args.negative_loss
        self.pn_loss["positive_align_loss"] = args.positive_align_loss
        self.pn_loss["negative_align_loss"] = args.negative_align_loss
        self.pn_loss["trade_off"] = args.trade_off
        self.pn_loss["trade_off_align"] = args.trade_off_align
        self.pn_loss["warmup_loss"] = args.warmup_loss
        self.pn_loss["warmup_align_loss"] = args.warmup_align_loss

        # active loss weights
        self.lrm = args.lrm
        self.lrel = args.lrel
        self.lkappa = args.lkappa
        self.ltoken = args.ltoken

        # deprecated TME branch weights, kept for CLI compatibility
        self.lpm = args.lpm
        self.lsa = args.lsa
        self.lrd = args.lrd

        # warmup
        self.warmup_epoch = args.warmup_epoch
        self.warmup_qformer = args.warmup_qformer
        self.warmup_proj = args.warmup_proj
        self.warmup_last = args.warmup_last
        self.dr_warmup_epoch = args.dr_warmup_epoch

        # partitioner
        self.partitioner = args.partitioner
        self.split_type = args.split_type
        self.threshold = args.threshold

        # DR-TME config
        self.kappa_min = args.kappa_min
        self.kappa_max = args.kappa_max
        self.topk_tokens = args.topk_tokens
        self.local_alpha = args.local_alpha
        self.rel_gmm_lambda = args.rel_gmm_lambda
        self.kappa_score_scale = args.kappa_score_scale
        self.min_sample_weight = args.min_sample_weight

        # experiment name
        self.exp_name = args.exp_name

    def __call__(self):
        display_dict = copy.deepcopy(self.__dict__)
        keys_to_remove = ["num_workers", "timestamp"]
        for key in keys_to_remove:
            if key in display_dict:
                del display_dict[key]
        return display_dict


params = Params()


# --------------------------
# Partitioner
# --------------------------
class Partitioner:
    """
    Original TME returns hard clean/noisy labels.
    DR-TME returns both hard labels and soft clean probabilities.
    """

    def __init__(self, type, split, threshold=0.5, timestamp=None, epoch=None, dataset_name=None):
        self.type = type
        self.split = split
        self.threshold = threshold
        self.timestamp = timestamp
        self.epoch = epoch
        self.dataset_name = dataset_name
        self.losses = None
        self.sims = None
        self.pred = None
        self.prob = None

    @staticmethod
    def _normalize(x):
        denom = (x.max() - x.min()).clamp_min(1e-8)
        return (x - x.min()) / denom

    def _pack_result(self):
        return {
            "hard_label": self.pred.float(),
            "clean_prob": self.prob.float(),
            "loss": self.losses.float() if self.losses is not None else None,
            "sim": self.sims.float() if self.sims is not None else None,
        }

    def fit_features(self, model, trainloader, txt_processors, debug=False):
        dataset = trainloader.dataset

        if self.type == "all_positive":
            logging.info("no partition, all positive")
            data_size = len(dataset)
            self.pred = torch.ones(data_size)
            self.prob = torch.ones(data_size)
            self.losses = torch.zeros(data_size)
            self.sims = torch.ones(data_size)
            return self._pack_result()

        logging.info("fitting partitioner...")

        model.eval()
        data_size = len(dataset)

        loss = torch.zeros(data_size)
        sim = torch.zeros(data_size)

        for reference_name, target_name, captions, index in tqdm(
            trainloader,
            ncols=150,
            mininterval=30,
        ):
            reference_images = dataset.get_image_features(reference_name).to(
                device,
                non_blocking=True,
            )
            target_images = dataset.get_image_features(target_name).to(
                device,
                non_blocking=True,
            )

            if self.dataset_name == "FashionIQ":
                flattened_captions = np.array(captions).T.flatten().tolist()
                captions = generate_randomized_fiq_caption(flattened_captions)

            captions = [txt_processors["eval"](caption) for caption in captions]

            with torch.no_grad():
                l, s = model.per_loss(reference_images, target_images, captions)

            for b in range(l.size(0)):
                loss[index[b]] = l[b].detach().cpu()
                sim[index[b]] = s[b].detach().cpu()

        self.losses = self._normalize(loss)
        self.sims = self._normalize(sim)

        self.pred = self.get_pred(self.type, debug=debug)
        return self._pack_result()

    def fit(self, model, trainloader, txt_processors):
        """
        Previous version without precomputed features.
        Kept for compatibility.
        """
        if self.type == "all_positive":
            logging.info("no partition, all positive")
            data_size = len(trainloader.dataset)
            self.pred = torch.ones(data_size)
            self.prob = torch.ones(data_size)
            self.losses = torch.zeros(data_size)
            self.sims = torch.ones(data_size)
            return self._pack_result()

        logging.info("fitting partitioner...")

        model.eval()
        data_size = len(trainloader.dataset)

        loss = torch.zeros(data_size)
        sim = torch.zeros(data_size)

        with tqdm(total=len(trainloader), mininterval=30) as t:
            for data_batch in trainloader:
                reference_image = data_batch["source_img_data"].to(device, non_blocking=True)
                target_image = data_batch["target_img_data"].to(device, non_blocking=True)

                captions = data_batch["mod"]["str"]

                if self.dataset_name == "FashionIQ":
                    flattened_captions = np.array(captions).T.flatten().tolist()
                    captions = generate_randomized_fiq_caption(flattened_captions)

                captions = [txt_processors["eval"](caption) for caption in captions]
                index = data_batch["index"]

                with torch.no_grad():
                    l, s = model.per_loss(reference_image, target_image, captions)

                for b in range(l.size(0)):
                    loss[index[b]] = l[b].detach().cpu()
                    sim[index[b]] = s[b].detach().cpu()

                t.update()

        self.losses = self._normalize(loss)
        self.sims = self._normalize(sim)

        self.pred = self.get_pred(self.type)
        return self._pack_result()

    def get_pred(self, type, threshold=None, debug=False):
        type = type.lower()

        if threshold is None:
            threshold = self.threshold

        if type == "gmm":
            input_loss = self.losses.reshape(-1, 1)
            input_sim = self.sims.reshape(-1, 1)

            input_data = input_loss if self.split == "loss" else input_sim

            gmm = GaussianMixture(
                n_components=2,
                max_iter=10,
                tol=1e-2,
                reg_covar=5e-4,
            )

            gmm.fit(input_data.cpu().numpy())

            clean_component_idx = (
                gmm.means_.argmin()
                if self.split == "loss"
                else gmm.means_.argmax()
            )

            self.prob = torch.tensor(
                gmm.predict_proba(input_data.cpu().numpy())[:, clean_component_idx],
                dtype=torch.float,
            )

            self.pred = (self.prob > threshold).float()

            if debug:
                save_path = f"partitioner_log/{self.timestamp}"
                if not os.path.exists(save_path):
                    os.makedirs(save_path)

                torch.save(self.losses, f"{save_path}/loss_{self.epoch}.pth")
                torch.save(self.sims, f"{save_path}/sim_{self.epoch}.pth")
                torch.save(self.prob, f"{save_path}/prob_{self.epoch}.pth")
                exit(0)

            area_num = torch.histc(
                torch.tensor(self.prob),
                bins=10,
                min=0.0,
                max=1.0,
            ).to(torch.int).tolist()

            logging.info(f"The counts in the equal areas are: {area_num}")

            clean_pro = self.pred.sum().item() / self.pred.shape[0]
            logging.info(f"the proportion of clean samples are {clean_pro}")

            return self.pred

        if type == "direct":
            if self.split == "loss":
                input_data = self.losses
                self.pred = (input_data < threshold).float()
                self.prob = 1.0 - input_data.clamp(0.0, 1.0)
            elif self.split == "sim":
                input_data = self.sims
                self.pred = (input_data > threshold).float()
                self.prob = input_data.clamp(0.0, 1.0)
            else:
                raise ValueError("the parameter split is invalid.")

            logging.info(
                f"the proportion of clean samples are {self.pred.sum().item() / self.pred.shape[0]}"
            )

            return self.pred

        if type == "percent":
            if self.split == "loss":
                input_data = self.losses
                noisy_indices = input_data.argsort(descending=True)[
                    : int(threshold * input_data.shape[0])
                ]
            elif self.split == "sim":
                input_data = self.sims
                noisy_indices = input_data.argsort(descending=False)[
                    : int(threshold * input_data.shape[0])
                ]
            else:
                raise ValueError("the parameter split is invalid.")

            self.pred = torch.ones_like(input_data)
            self.pred[noisy_indices] = 0.0
            self.prob = self.pred.float()

            logging.info(
                f"the proportion of clean samples are {self.pred.sum().item() / self.pred.shape[0]}"
            )

            return self.pred

        raise ValueError("the parameter type is invalid.")

    def get_prob(self):
        if self.prob is None:
            raise KeyError("prob does not exist")
        return self.prob


def custom_json_dumps(data, indent=4):
    def serialize(obj, indent_level=0):
        if isinstance(obj, dict):
            items = []
            for key, value in obj.items():
                items.append(
                    f'\n{" " * indent * (indent_level + 1)}'
                    f'"{key}": {serialize(value, indent_level + 1)}'
                )
            return f'{{{",".join(items)}\n{" " * indent * indent_level}}}'

        if isinstance(obj, list):
            items = [json.dumps(item, indent=0) for item in obj]
            return f'[{", ".join(items)}]'

        return json.dumps(obj)

    return serialize(data)