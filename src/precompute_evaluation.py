import torch
import numpy as np
from utility import device
import logging
from tqdm import tqdm
from statistics import mean
import data


def evaluate_features(model, dataset, text_preprocessor):
    acc_dict = {}

    if isinstance(dataset, data.CIRR):
        dataset_name = "CIRR"
    elif isinstance(dataset, data.FashionIQ):
        dataset_name = "FashionIQ"
    elif isinstance(dataset, data.Shoes):
        dataset_name = "Shoes"
    else:
        raise ValueError(f"Unknown dataset type: {type(dataset)}")

    if dataset_name == "FashionIQ":
        acc_dict["acc"] = 0.0

        for category in ["dress", "shirt", "toptee"]:
            dataset.set_specific_dress_type(category)
            acc_dict[category] = compute_metric_features(
                model,
                dataset,
                text_preprocessor,
                category=category,
            )
            acc_dict["acc"] += acc_dict[category]["acc"]

        acc_dict["acc"] /= 3
        acc_dict["mean"] = acc_dict["acc"]
        torch.cuda.empty_cache()

    else:
        dataset.set_specific_dress_type(None) if hasattr(dataset, "set_specific_dress_type") else None
        acc_dict = compute_metric_features(
            model,
            dataset,
            text_preprocessor,
            category=dataset_name,
        )

    logging.info(f"current metric acc: {acc_dict['acc']}")
    return acc_dict


def _prepare_captions(captions, text_preprocessor, category):
    """
    FashionIQ:
        captions 是两个句子，需要拼成一句。
    CIRR / Shoes:
        captions 是单句，直接处理。
    """
    if category in ["FashionIQ", "dress", "shirt", "toptee"]:
        captions = np.array(captions).flatten().tolist()
        captions = [
            f"{captions[i].strip('.?, ').capitalize()} and {captions[i + 1].strip('.?, ')}"
            for i in range(0, len(captions), 2)
        ]
        captions = [text_preprocessor(item) for item in captions]
        return captions

    captions = [text_preprocessor(item) for item in captions]
    return captions


def compute_metric_features(model, dataset, text_preprocessor, category):
    """
    Compute metric results for CIRR / FashionIQ / Shoes.

    CIRR:
        Recall@1/5/10/50 + subset Recall@1/2/3

    FashionIQ:
        Recall@10/50

    Shoes:
        Recall@1/10/50
        并且像 CIRR 一样剔除 reference image。
    """
    Qformer_bs = 256
    n_images = len(dataset.current_image_names)

    F_images = []

    print("Evaluation for", category)
    print("compute image last hidden states")
    print("num_targets: ", n_images, end="\t")
    print("num_queries: ", len(dataset))

    for idx in tqdm(range(0, n_images, Qformer_bs), ncols=120, mininterval=30):
        cur_image_embed = dataset.get_image_features(
            dataset.current_image_names[idx:idx + Qformer_bs]
        ).to(device)

        with torch.no_grad():
            F_image = model.encode_image(cur_image_embed)

        F_images.append(F_image)

    F_images = torch.cat(F_images, dim=0)

    name_to_idx = {name: i for i, name in enumerate(dataset.current_image_names)}
    index_names = dataset.current_image_names

    target_names = []
    reference_names = []
    distances = []
    subset_names = []

    print("Compute similarity: ")

    query_bs = 32

    for idx in tqdm(range(0, len(dataset), query_bs), ncols=120, mininterval=30):
        batch = dataset[idx:idx + query_bs]

        if category == "CIRR":
            reference_name, target_name, captions, group_members = batch
        else:
            reference_name, target_name, captions, _ = batch

        r_indices = [name_to_idx[name] for name in reference_name]
        F_r = F_images[r_indices]

        captions = _prepare_captions(
            captions=captions,
            text_preprocessor=text_preprocessor,
            category=category,
        )

        with torch.no_grad():
            distance = model.inference(F_r, F_images, captions)

        distance = distance.to("cpu")
        distances.append(distance)

        target_names.extend(target_name)
        reference_names.extend(reference_name)

        if category == "CIRR":
            subset_names.extend(group_members)

    distances = torch.vstack(distances)
    distances = 1 - distances

    sorted_indices = torch.argsort(distances, dim=-1).cpu()
    sorted_index_names = np.array(index_names)[sorted_indices]

    # CIRR / Shoes 都需要剔除 reference image 自身
    if category in ["CIRR", "Shoes"]:
        reference_mask = torch.tensor(
            sorted_index_names
            != np.repeat(np.array(reference_names), len(index_names)).reshape(len(target_names), -1)
        )
        sorted_index_names = sorted_index_names[reference_mask].reshape(
            sorted_index_names.shape[0],
            sorted_index_names.shape[1] - 1,
        )

    labels = torch.tensor(
        sorted_index_names
        == np.repeat(np.array(target_names), sorted_index_names.shape[1]).reshape(len(target_names), -1)
    )

    if category == "CIRR":
        subset_names = np.array(subset_names)
        group_mask = (sorted_index_names[..., None] == subset_names[:, None, :]).sum(-1).astype(bool)
        group_labels = labels[group_mask].reshape(labels.shape[0], -1)

        recall_at1 = (torch.sum(labels[:, :1]) / len(labels)).item() * 100
        recall_at5 = (torch.sum(labels[:, :5]) / len(labels)).item() * 100
        recall_at10 = (torch.sum(labels[:, :10]) / len(labels)).item() * 100
        recall_at50 = (torch.sum(labels[:, :50]) / len(labels)).item() * 100

        group_recall_at1 = (torch.sum(group_labels[:, :1]) / len(group_labels)).item() * 100
        group_recall_at2 = (torch.sum(group_labels[:, :2]) / len(group_labels)).item() * 100
        group_recall_at3 = (torch.sum(group_labels[:, :3]) / len(group_labels)).item() * 100

        acc_dict = {
            "group_recall_at1": group_recall_at1,
            "group_recall_at2": group_recall_at2,
            "group_recall_at3": group_recall_at3,
            "recall_at1": recall_at1,
            "recall_at5": recall_at5,
            "recall_at10": recall_at10,
            "recall_at50": recall_at50,
        }

        acc_dict["acc"] = mean(list(acc_dict.values()))
        acc_dict["mean"] = acc_dict["acc"]

    elif category == "Shoes":
        recall_at1 = (torch.sum(labels[:, :1]) / len(labels)).item() * 100
        recall_at10 = (torch.sum(labels[:, :10]) / len(labels)).item() * 100
        recall_at50 = (torch.sum(labels[:, :50]) / len(labels)).item() * 100

        acc_dict = {
            "recall_at1": recall_at1,
            "recall_at10": recall_at10,
            "recall_at50": recall_at50,
        }

        acc_dict["acc"] = mean([recall_at1, recall_at10, recall_at50])
        acc_dict["mean"] = acc_dict["acc"]

    else:
        recall_at10 = (torch.sum(labels[:, :10]) / len(labels)).item() * 100
        recall_at50 = (torch.sum(labels[:, :50]) / len(labels)).item() * 100

        acc_dict = {
            "recall_at10": recall_at10,
            "recall_at50": recall_at50,
        }

        acc_dict["acc"] = mean([recall_at10, recall_at50])
        acc_dict["mean"] = acc_dict["acc"]

    logging.info(f"metric result for {category}: {acc_dict}")
    print(acc_dict)

    return acc_dict