import torch
from lavis.models import load_model_and_preprocess
import utility
import data
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
import logging
import sys
import argparse
from utility import device
import os
import gc


def compute_vit_features(dataset_name, split, precompute_size, num_works, save_dtype="float16"):
    """
    Memory-safe FashionIQ/CIRR ViT feature precomputation.

    Original TME code:
        images = []
        images.append(batch_features.cpu())
        images = torch.cat(images, dim=0)

    Problem:
        torch.cat creates a second full copy of all features, so CPU RAM may double
        at the end and the process can be killed.

    This version:
        1. Computes the first batch.
        2. Pre-allocates the final tensor once.
        3. Writes every batch into the final tensor by slice.
        4. Avoids torch.cat and reduces CPU memory peak.
    """
    blip_model_name = "blip2_cir_image_diff_features"
    backbone = "pretrain"

    blip_model, vis_processors, txt_processors = load_model_and_preprocess(
        name=blip_model_name,
        model_type=backbone,
        is_eval=False,
        device=device,
    )

    update_method = getattr(blip_model, "_update_f_former", None)
    if callable(update_method):
        blip_model._update_f_former()

    blip_model.eval()

    preprocess = utility.targetpad_transform(target_ratio=1.25, dim=224)

    train_gallery = data.get_dataset(
        dataset_name,
        preprocess,
        split,
        mode="gallery",
        noise_ratio=0.0,
    )

    dataloader = DataLoader(
        dataset=train_gallery,
        batch_size=precompute_size,
        num_workers=num_works,
        pin_memory=True,
        drop_last=False,
        shuffle=False,
    )

    logging.info("Start Precomputation")
    logging.info(f"Dataset: {dataset_name}")
    logging.info(f"Split: {split}")
    logging.info(f"Total image: {len(train_gallery)}")
    logging.info(f"Save dtype: {save_dtype}")

    all_images = None
    image_names = []
    write_ptr = 0

    if save_dtype == "float16":
        target_dtype = torch.float16
    elif save_dtype == "bfloat16":
        target_dtype = torch.bfloat16
    elif save_dtype == "float32":
        target_dtype = torch.float32
    else:
        raise ValueError(f"Unsupported save_dtype: {save_dtype}")

    with torch.no_grad():
        for image_name, image in tqdm(dataloader, ncols=80):
            image = image.to(device, non_blocking=True)

            # torch.cuda.amp.autocast is deprecated in newer PyTorch,
            # but still works. Use torch.amp.autocast when available.
            try:
                autocast_ctx = torch.amp.autocast("cuda")
            except Exception:
                autocast_ctx = torch.cuda.amp.autocast()

            with autocast_ctx:
                batch_embeds = blip_model.vit_encode(image)

            batch_embeds = batch_embeds.detach().to("cpu", dtype=target_dtype)

            batch_size = batch_embeds.shape[0]

            if all_images is None:
                feature_shape = batch_embeds.shape[1:]
                all_images = torch.empty(
                    (len(train_gallery), *feature_shape),
                    dtype=target_dtype,
                    device="cpu",
                )
                logging.info(f"Pre-allocated feature tensor: {all_images.shape}")
                logging.info(f"Feature dtype: {all_images.dtype}")

            all_images[write_ptr: write_ptr + batch_size].copy_(batch_embeds)
            write_ptr += batch_size

            image_names.extend(list(image_name))

            del image
            del batch_embeds

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if write_ptr != len(train_gallery):
        raise RuntimeError(
            f"Feature number mismatch: wrote {write_ptr}, expected {len(train_gallery)}"
        )

    name_to_idx = {item: i for i, item in enumerate(image_names)}

    logging.info("Done")
    logging.info(f"total_shape: {all_images.shape}")
    logging.info(f"num_type: {all_images.dtype}")
    logging.info(f"name_to_idx size: {len(name_to_idx)}")

    return all_images, name_to_idx


def parser_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        help="dataset to compute its Vit features",
        default="CIRR",
    )
    parser.add_argument(
        "--split",
        help="the split of the dataset",
        default="train",
    )
    parser.add_argument(
        "--batch_size",
        help="the batch_size of vit encoding",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--num_works",
        help="the numworks of a dataloader",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--gpu",
        help="the device index of your gpu",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--log_file_name",
        help="the name of log file",
        default="precomputation",
    )
    parser.add_argument(
        "--save_dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="dtype used to store precomputed features. float16 is recommended.",
    )

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parser_args()

    if args.dataset.lower() == "cirr":
        args.dataset = "CIRR"
    elif args.dataset.lower() == "fashioniq":
        args.dataset = "FashionIQ"
    else:
        raise ValueError(f"The name of dataset {args.dataset} is invalid.")

    log_format = "%(asctime)s: %(message)s"
    date_format = "%Y-%m-%d-%H-%M-%S"

    logging.basicConfig(
        stream=sys.stdout,
        level=logging.INFO,
        format=log_format,
        datefmt=date_format,
    )

    os.makedirs("./log_TME/other", exist_ok=True)
    log_file_path = f"./log_TME/other/{args.log_file_name}.log"

    fh = logging.FileHandler(log_file_path)
    fh.setFormatter(logging.Formatter(log_format, datefmt=date_format))
    logging.getLogger().addHandler(fh)

    utility.set_device(args.gpu)

    logging.info("Arguments:")
    for k in args.__dict__.keys():
        logging.info(f" {k}:, {str(args.__dict__[k])}")

    dataset_name = args.dataset
    split = args.split
    precompute_size = args.batch_size
    num_works = args.num_works

    images, name_to_idx = compute_vit_features(
        dataset_name=dataset_name,
        split=split,
        precompute_size=precompute_size,
        num_works=num_works,
        save_dtype=args.save_dtype,
    )

    os.makedirs(f"./features/{dataset_name}", exist_ok=True)

    image_save_path = f"./features/{dataset_name}/{split}_images.pt"
    idx_save_path = f"./features/{dataset_name}/{split}_name_to_idx.json"

    logging.info(f"Saving features to: {image_save_path}")

    torch.save(images, image_save_path)

    with open(idx_save_path, "w+") as f:
        json.dump(name_to_idx, f)

    logging.info("Precomputation done")

    del images
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()