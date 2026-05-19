import argparse
import numpy as np
import pandas as pd
import random
import torch
import os
import logging
import json
import copy

import torch.utils
import torch.utils.data

from torch.optim.lr_scheduler import OneCycleLR
from lavis.models import load_model_and_preprocess

from utility import base_path, device, params
import utility
from tqdm import tqdm
import data

from precompute_evaluation import evaluate_features


def set_seed(seed: int = 42, shuffle_seed: int = 42) -> None:
    np.random.seed(seed)
    random.seed(shuffle_seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed set as {seed}")


def _set_dr_config(model, args):
    if hasattr(model, "set_reliability_config"):
        model.set_reliability_config(
            kappa_min=args.kappa_min,
            kappa_max=args.kappa_max,
            topk_tokens=args.topk_tokens,
            local_alpha=args.local_alpha,
            rel_gmm_lambda=args.rel_gmm_lambda,
            kappa_score_scale=args.kappa_score_scale,
            min_sample_weight=args.min_sample_weight,
        )


def blip_finetune(args):
    blip_model_name = "blip2_cir_image_diff_features"

    if args.exp_name:
        training_path = base_path / "log_TME" / f"{args.dataset}" / args.exp_name
    else:
        training_path = base_path / "log_TME" / f"{args.dataset}" / args.timestamp

    os.makedirs(training_path, exist_ok=True)

    backbone = args.backbone

    blip_model, vis_processors, txt_processors = load_model_and_preprocess(
        name=blip_model_name,
        model_type=backbone,
        is_eval=False,
        device=device,
    )

    update_method = getattr(blip_model, "_update_f_former", None)
    if callable(update_method):
        blip_model._update_f_former()

    _set_dr_config(blip_model, args)

    preprocess = utility.targetpad_transform(target_ratio=1.25, dim=224)

    dataset = data.get_dataset(
        args.dataset,
        preprocess,
        "train",
        mode="relative",
        noise_ratio=args.noise_ratio,
    )

    valset = data.get_dataset(
        args.dataset,
        preprocess,
        "val",
        mode="relative",
    )

    learning_rate = args.lr
    num_epochs = args.num_epochs

    # Active loss weights.
    # PTE: lsa/lrd removed from active objective.
    # TOP: lpm removed from active objective.
    loss_balance_dict = {
        "lrm": args.lrm,
        "lrel": args.lrel,
        "lkappa": args.lkappa,
        "ltoken": args.ltoken,
    }

    optimizer = torch.optim.AdamW(
        [
            {
                "params": filter(lambda p: p.requires_grad, blip_model.parameters()),
                "lr": learning_rate,
                "betas": (0.9, 0.98),
                "eps": 1e-7,
                "weight_decay": args.weight_decay,
            }
        ]
    )

    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        shuffle=True,
    )

    scheduler = OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        pct_start=1.5 / num_epochs,
        div_factor=100.0,
        steps_per_epoch=len(dataloader),
        epochs=num_epochs,
    )

    scaler = torch.cuda.amp.GradScaler()

    training_log_frame = pd.DataFrame()
    accuracy_list = []
    best_acc = 0.0

    dataset.load_image_features()
    valset.load_image_features()

    for epoch in range(num_epochs):
        warmup = None
        pn_loss = copy.deepcopy(args.pn_loss)

        # DR-TME only uses warmup to avoid unstable early GMM partitioning.
        # The old qformer/proj/last warmup exists for compatibility, but no longer controls PTE/TOP.
        if epoch < args.dr_warmup_epoch:
            warmup = "warmup"

        logging.info("Epoch {}/{}".format(epoch + 1, args.num_epochs))

        partitioner_type = args.partitioner

        if warmup is not None:
            partitioner_type = "all_positive"
            pn_loss["positive_loss"] = pn_loss["warmup_loss"]
            pn_loss["negative_loss"] = "None"
            pn_loss["positive_align_loss"] = pn_loss["warmup_align_loss"]
            pn_loss["negative_align_loss"] = "None"
            pn_loss["trade_off"] = 1.0
            pn_loss["trade_off_align"] = 1.0

        partitioner = utility.Partitioner(
            partitioner_type,
            args.split_type,
            args.threshold,
            timestamp=args.timestamp,
            epoch=epoch,
            dataset_name=args.dataset,
        )

        partition_info = partitioner.fit_features(
            blip_model,
            dataloader,
            txt_processors,
            debug=args.debug,
        )

        label_mask = partition_info["hard_label"].to(device)
        clean_prob = partition_info["clean_prob"].to(device)

        train_running_results = {"images_in_epoch": 0}
        train_bar = tqdm(dataloader, ncols=120, mininterval=30)

        for reference_name, target_hard_name, captions, index in train_bar:
            reference_images = dataset.get_image_features(reference_name).to(
                device,
                non_blocking=True,
            )
            target_images = dataset.get_image_features(target_hard_name).to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad()

            labels = label_mask[index]
            clean_prob_batch = clean_prob[index]

            if args.dataset == "FashionIQ":
                flattened_captions = np.array(captions).T.flatten().tolist()
                captions = utility.generate_randomized_fiq_caption(flattened_captions)

            captions = [txt_processors["eval"](caption) for caption in captions]

            blip_model.train()

            samples = {
                "image": reference_images,
                "target": target_images,
                "text_input": captions,
            }

            extra = {
                "clean_prob": clean_prob_batch,
                "epoch": epoch,
            }

            with torch.cuda.amp.autocast():
                loss_dict = blip_model(
                    samples,
                    labels,
                    pn_loss,
                    warmup=warmup,
                    extra=extra,
                )

                loss = torch.tensor(0.0, device=device)

                for key, value in loss_dict.items():
                    if key in loss_balance_dict:
                        loss = loss + loss_balance_dict[key] * value

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            images_in_batch = reference_images.shape[0]

            for key, value in loss_dict.items():
                if key not in train_running_results:
                    train_running_results[key] = 0.0

                train_running_results[key] += (
                    value.detach().float().cpu().item() * images_in_batch
                )

            if "total_loss" not in train_running_results:
                train_running_results["total_loss"] = 0.0

            train_running_results["total_loss"] += (
                loss.detach().float().cpu().item() * images_in_batch
            )
            train_running_results["images_in_epoch"] += images_in_batch

            bar_content = ""
            for key in train_running_results:
                if key != "images_in_epoch":
                    bar_content += (
                        f"{key}: "
                        f"{train_running_results[key] / train_running_results['images_in_epoch']:.3f}, "
                    )

            train_bar.set_description(
                desc=f"[{epoch + 1}/{num_epochs}] {bar_content}",
                refresh=False,
            )

        loss_log_dict = {"epoch": epoch}

        for key in train_running_results.keys():
            if key != "images_in_epoch":
                loss_log_dict[key] = float(
                    train_running_results[key]
                    / train_running_results["images_in_epoch"]
                )

        training_log_frame = pd.concat(
            [
                training_log_frame,
                pd.DataFrame(data=loss_log_dict, index=[0]),
            ]
        )

        training_log_frame.to_csv(
            training_path / "train_metrics.csv",
            index=False,
        )

        # Evaluation
        blip_model.eval()
        accuracy_dict = evaluate_features(
            model=blip_model,
            dataset=valset,
            text_preprocessor=txt_processors["eval"],
        )

        cur_acc = accuracy_dict["acc"]

        if cur_acc > best_acc and args.save_training:
            best_acc = cur_acc
            logging.info("Save the current best model weights by mean average")
            torch.save(blip_model.state_dict(), training_path / "best_model.pth")

        accuracy_list.append(accuracy_dict["acc"])

        with open("./res_acc.log", "a+") as f:
            f.write(f"{args.timestamp}: {args.exp_name}\n")
            f.write(f"{str(accuracy_dict)}\n")

    if args.save_training:
        logging.info("Save the last epoch model")
        torch.save(blip_model.state_dict(), training_path / "last_epoch_model.pth")

    return accuracy_list


def parse_args():
    parser = argparse.ArgumentParser()

    # dataset
    parser.add_argument("--dataset", type=str, default="CIRR")
    parser.add_argument("--noise_ratio", type=float, default=0.0)
    parser.add_argument("--nc_type", type=str, default="mix")
    parser.add_argument("--method", type=str, default="image_diff")
    parser.add_argument("--debug", action="store_true", help="debug the partitioner")

    # basic setting
    parser.add_argument("--backbone", type=str, default="pretrain")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle_seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=9)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--gpu", type=str, default=0)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_epochs", type=int, default=30)

    # original TME settings, kept for compatibility
    parser.add_argument("--positive_loss", type=str, default="RCL")
    parser.add_argument("--negative_loss", type=str, default="None")
    parser.add_argument("--positive_align_loss", type=str, default="MSE")
    parser.add_argument("--negative_align_loss", type=str, default="None")
    parser.add_argument("--trade_off", type=float, default=1.0)
    parser.add_argument("--trade_off_align", type=float, default=1.0)

    # active loss weights
    parser.add_argument(
        "--lrm",
        type=float,
        default=1.0,
        help="main retrieval loss weight",
    )
    parser.add_argument(
        "--lrel",
        type=float,
        default=0.1,
        help="triplet reliability supervision loss weight",
    )
    parser.add_argument(
        "--lkappa",
        type=float,
        default=0.02,
        help="kappa calibration loss weight",
    )
    parser.add_argument(
        "--ltoken",
        type=float,
        default=0.01,
        help="token denoising sparsity loss weight",
    )

    # deprecated TME branch weights, kept to avoid breaking existing train.sh
    parser.add_argument(
        "--lpm",
        type=float,
        default=0.0,
        help="deprecated TOP loss weight; not used in DR-TME",
    )
    parser.add_argument(
        "--lsa",
        type=float,
        default=0.0,
        help="deprecated PTE alignment loss weight; not used in DR-TME",
    )
    parser.add_argument(
        "--lrd",
        type=float,
        default=0.0,
        help="deprecated PTE retrieval loss weight; not used in DR-TME",
    )

    # warmup
    parser.add_argument("--warmup_epoch", type=int, default=0)
    parser.add_argument("--warmup_qformer", type=int, default=3)
    parser.add_argument("--warmup_proj", type=int, default=2)
    parser.add_argument("--warmup_last", type=int, default=1)
    parser.add_argument("--dr_warmup_epoch", type=int, default=3)
    parser.add_argument("--warmup_loss", type=str, default="RCL")
    parser.add_argument("--warmup_align_loss", type=str, default="MSE")

    # partitioner
    parser.add_argument("--partitioner", type=str, default="GMM")
    parser.add_argument("--split_type", type=str, default="loss")
    parser.add_argument("--threshold", type=float, default=0.5)

    # DR-TME hyper-parameters
    parser.add_argument("--kappa_min", type=float, default=1.0)
    parser.add_argument("--kappa_max", type=float, default=25.0)
    parser.add_argument("--topk_tokens", type=int, default=8)
    parser.add_argument("--local_alpha", type=float, default=0.5)
    parser.add_argument("--rel_gmm_lambda", type=float, default=0.5)
    parser.add_argument("--kappa_score_scale", type=float, default=0.20)
    parser.add_argument("--min_sample_weight", type=float, default=0.05)

    # save
    parser.add_argument("--save_training", action="store_true")
    parser.add_argument("--exp_name", type=str, default="")

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()

    utility.set_device(args.gpu)
    set_seed(args.seed, args.shuffle_seed)

    if args.dataset.lower() == "cirr":
        args.dataset = "CIRR"
    elif args.dataset.lower() == "fashioniq":
        args.dataset = "FashionIQ"
    else:
        raise ValueError(f"The name of dataset {args.dataset} is invalid.")

    log_folder_path, timestamp = utility.get_log(args.dataset, args.exp_name)
    args.timestamp = timestamp

    file_name = "./log_TME/parameters.json"
    os.makedirs("./log_TME", exist_ok=True)

    utility.Params.initialize(args)

    logging.info("Arguments:")
    for k in args.__dict__.keys():
        logging.info(f" {k}:, {str(args.__dict__[k])}")

    accuracy_list = blip_finetune(params)

    this_dict = {
        timestamp: {
            "parameters": params(),
            "accuracies": [round(num, 2) for num in accuracy_list],
            "max_acc": round(max(accuracy_list), 2),
            "max_acc_epoch": int(np.argmax(accuracy_list) + 1),
            "last_epoch_acc": round(accuracy_list[-1], 2),
        }
    }

    if os.path.exists(file_name):
        with open(file_name, "r") as json_file:
            my_dict = json.load(json_file)
        my_dict.update(this_dict)
    else:
        my_dict = this_dict

    formatted_json_string = utility.custom_json_dumps(my_dict, indent=2)

    with open(file_name, "w") as f:
        f.write(formatted_json_string)