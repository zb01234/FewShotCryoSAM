import argparse
import os
import cv2
import yaml
import torch
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import datasets
import csv
import models
import utils
from utils import *
from torchvision import transforms
from mmcv.runner import load_checkpoint
import csv
import statistics as st
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)


# 计算 dice, iou, precision, recall, f1
def calculate_metrics(pred, gt):
    pred = pred.flatten()
    gt = gt.flatten()

    tp = np.sum((pred == 1) & (gt == 1))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    tn = np.sum((pred == 0) & (gt == 0))

    epsilon = 1e-7  # To avoid division by zero

    dice = (2 * tp + epsilon) / (2 * tp + fp + fn + epsilon)
    iou = (tp + epsilon) / (tp + fp + fn + epsilon)
    precision = (tp + epsilon) / (tp + fp + epsilon)
    recall = (tp + epsilon) / (tp + fn + epsilon)
    f1 = 2 * (precision * recall) / (precision + recall + epsilon)

    return dice, iou, precision, recall, f1

# 保存评价指标到文件
def save_metrics_to_file(all_metrics, average_metrics, iou_list, dice_list, precision_list, recall_list, f1_list,
                         filename='all_metrics.txt'):
    """
    Save individual image metrics and also lists of metrics at the end.

    all_metrics: List of dictionaries containing metrics per image
    average_metrics: Dictionary containing average metrics
    iou_list, dice_list, precision_list, recall_list, f1_list: Lists to store metrics for all images
    filename: Path of the file to save the metrics
    """
    with open(filename, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'dice', 'iou', 'precision', 'recall', 'f1'])
        writer.writeheader()

        # Save individual image metrics
        for metric in all_metrics:
            writer.writerow(metric)

        # Add a separator
        writer.writerow({k: '-' * 10 for k in writer.fieldnames})

        # Add average metrics
        writer.writerow({
            'filename': 'AVERAGE',
            'dice': f"{average_metrics['dice']:.4f}",
            'iou': f"{average_metrics['iou']:.4f}",
            'precision': f"{average_metrics['precision']:.4f}",
            'recall': f"{average_metrics['recall']:.4f}",
            'f1': f"{average_metrics['f1']:.4f}"
        })

        # Add lists of all metrics at the end
        f.write("\n\nIoU List:\n")
        f.write(", ".join([f"{iou:.4f}" for iou in iou_list]) + "\n")

        f.write("Dice List:\n")
        f.write(", ".join([f"{dice:.4f}" for dice in dice_list]) + "\n")

        f.write("Precision List:\n")
        f.write(", ".join([f"{precision:.4f}" for precision in precision_list]) + "\n")

        f.write("Recall List:\n")
        f.write(", ".join([f"{recall:.4f}" for recall in recall_list]) + "\n")

        f.write("F1 List:\n")
        f.write(", ".join([f"{f1:.4f}" for f1 in f1_list]) + "\n")

# 计算评判指标和生成输出
def eval_psnr(args, loader, model, star_writer, save_dir, verbose=False, org_image_size=(4096, 4096)):
    model.to(device)
    model.eval()

    metric_averagers = {
        'dice': utils.Averager(),
        'iou': utils.Averager(),
        'precision': utils.Averager(),
        'recall': utils.Averager(),
        'f1': utils.Averager()
    }

    pbar = tqdm(loader, leave=False, desc='val')

    all_metrics = []

    # for idx, batch in enumerate(pbar):
    #     for k, v in batch.items():
    #         if k != 'filename':
    #             # batch[k] = v.to(device)
    #             batch[k] = v.cuda()
    for batch in pbar:
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.cuda()

        inp = batch['inp']
        gt = batch['gt']
        filenames = batch['filename']  # Get filenames from the batch

        pred = torch.sigmoid(model.infer(inp))
        pred = (pred > 0.5).float()

        for i in range(inp.shape[0]):
            # Convert to numpy arrays
            pred_np = pred[i].cpu().numpy()
            gt_np = gt[i].cpu().numpy()

            dice, iou, precision, recall, f1 = calculate_metrics(pred_np, gt_np)
            metrics = {
                'filename': filenames[i],
                'dice': dice,
                'iou': iou,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
            all_metrics.append(metrics)

            for key, value in metrics.items():
                if key != 'filename':
                    metric_averagers[key].add(value, 1)

            generate_output(args, inp[i], gt[i], pred[i], filenames[i], star_writer, output_dir=save_dir,
                            org_image_size=org_image_size)

        if verbose:
            pbar.set_description('val Dice: {:.4f}, IoU: {:.4f}, F1: {:.4f}'.format(
                metric_averagers['dice'].item(),
                metric_averagers['iou'].item(),
                metric_averagers['f1'].item()
            ))

    average_metrics = {key: averager.item() for key, averager in metric_averagers.items()}
    return all_metrics, average_metrics

# 使用霍夫圆变换统计真实掩码中的圆形粒子数量
def count_circles_hough(mask, dp=1.2, min_dist=20, param1=50, param2=30, min_radius=5, max_radius=50):
    """
    Count circular particles in a mask using the Hough Circle Transform.

    Parameters:
    - mask: The mask image where circles are to be counted.
    - dp: Inverse ratio of the accumulator resolution to the image resolution (default: 1.2).
    - min_dist: Minimum distance between detected centers (default: 20).
    - param1: Higher threshold for the Canny edge detector (default: 50).
    - param2: Accumulator threshold for the circle centers at the detection stage (default: 30).
    - min_radius: Minimum circle radius (default: 5).
    - max_radius: Maximum circle radius (default: 50).

    Returns:
    - The number of detected circles.
    """
    circles = cv2.HoughCircles(mask, cv2.HOUGH_GRADIENT, dp=dp, minDist=min_dist,
                               param1=param1, param2=param2, minRadius=min_radius, maxRadius=max_radius)
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        return len(circles)
    return 0


def detect_circular_particles(
    binary_mask_8bit,
    particle_radius
):
    """
    稳健版颗粒中心检测：
    - 输入：已清洗的二值 mask（0/255）
    - 输出：颗粒中心 (x, y)
    """

    binary_mask = (binary_mask_8bit > 0).astype(np.uint8)

    # 距离变换
    distance = ndi.distance_transform_edt(binary_mask)

    expected_area = np.pi * particle_radius ** 2
    valid_centers = []

    # 连通域分析
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        if area < expected_area * 0.3:
            continue

        region_mask = (labels == i)

        # ========== 估计该区域最多几个颗粒 ==========
        max_particles = max(1, int(round(area / expected_area)))

        # ========== 在该区域内找局部峰 ==========
        region_distance = distance * region_mask

        coords = peak_local_max(
            region_distance,
            min_distance=int(particle_radius * 0.5),
            threshold_abs=particle_radius * 0.3,
            num_peaks=max_particles
        )

        for (y, x) in coords:
            valid_centers.append((x, y))

    return binary_mask, distance, valid_centers



def generate_output(
    args,
    org_image,
    gt,
    pred_mask,
    filename,
    star_writer,
    output_dir,
    org_image_size=(4096, 4096)
):
    height, width = org_image.shape[1], org_image.shape[2]

    # ========== 原始图像 ==========
    original_image = org_image.detach().cpu().permute(1, 2, 0).numpy()
    original_image = cv2.resize(
        original_image,
        (config['model']['args']['inp_size'], config['model']['args']['inp_size'])
    )
    original_image = (original_image - original_image.min()) / (
        original_image.max() - original_image.min() + 1e-8
    )

    # ========== GT mask ==========
    original_mask = gt.detach().cpu().squeeze().numpy()

    # ========== Predicted mask ==========
    predicted_mask = pred_mask.detach().cpu().numpy().reshape(
        config['model']['args']['inp_size'],
        config['model']['args']['inp_size']
    )
    predicted_mask = np.clip(predicted_mask, 0, 1)

    # 坐标系统一（与你原来一致）
    predicted_mask = np.rot90(predicted_mask, k=3)
    predicted_mask = predicted_mask.T
    predicted_mask_8bit = (predicted_mask * 255).astype(np.uint8)

    # =========================================================
    # ✅ 新增：连通域清洗（非常关键）
    # =========================================================
    expected_area = np.pi * args.particle_radius ** 2

    num_labels, labels_cc, stats, _ = cv2.connectedComponentsWithStats(
        predicted_mask_8bit, connectivity=8
    )

    clean_mask = np.zeros_like(predicted_mask_8bit)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        # 保守策略：去小噪声 + 去极大垃圾
        # if expected_area * 0.25 <= area <= expected_area * 20.0:
        if expected_area * 0.3 <= area:
            clean_mask[labels_cc == i] = 255

    # =========================================================
    # ✅ 检测中心（新 detect）
    # =========================================================
    binary_mask, distance, valid_centers = detect_circular_particles(
        clean_mask,
        particle_radius=args.particle_radius
    )

    # =========================================================
    # 坐标缩放到原图
    # =========================================================
    original_width, original_height = org_image_size
    scale_x = original_width / width
    scale_y = original_height / height

    original_image = np.rot90(original_image, k=3)
    original_image = original_image.T
    original_image = np.transpose(original_image, (1, 2, 0))

    original_mask = np.rot90(original_mask, k=3)
    original_mask = original_mask.T

    # =========================================================
    # >>> MODIFIED <<< 可视化图像：在原始图像上画圆
    # =========================================================
    original_image_vis = (original_image * 255).astype(np.uint8)
    original_image_vis = cv2.cvtColor(original_image_vis, cv2.COLOR_RGB2BGR)


    # 可视化
    mask_bgr = cv2.cvtColor(clean_mask, cv2.COLOR_GRAY2BGR)

    circle_count = 0
    for (x, y) in valid_centers:
        # cv2.circle(mask_bgr, (x, y), args.particle_radius, (0, 0, 255), 2)  # 在掩码上画圈
        cv2.circle(original_image_vis, (x, y), args.particle_radius, (0, 0, 255), 2)    # 在原图上画圈

        scaled_x = int(round(x * scale_x))
        scaled_y = int(round(y * scale_y))
        scaled_diameter = int(round(2 * args.particle_radius * (scale_x + scale_y) / 2))

        star_writer.writerow([
            filename.rsplit('_', 1)[0] + '.mrc',
            scaled_x,
            scaled_y,
            scaled_diameter
        ])
        circle_count += 1

    # ========== Plot ==========
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(original_image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(original_mask, cmap="gray")
    axes[1].set_title("Original Mask")
    axes[1].axis("off")

    axes[2].imshow(clean_mask, cmap="gray")
    axes[2].set_title("Cleaned Predicted Mask")
    axes[2].axis("off")

    # axes[3].imshow(cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB))
    # axes[3].set_title(f"Detected Centers: {circle_count}")
    # axes[3].axis("off")

    # >>> MODIFIED <<< 第4幅图显示“原图 + 检测圆”
    axes[3].imshow(cv2.cvtColor(original_image_vis, cv2.COLOR_BGR2RGB))
    axes[3].set_title(f"Detected Centers: {circle_count}")
    axes[3].axis("off")

    plt.tight_layout(pad=2.0)
    plt.savefig(f"{output_dir}/{filename}.png")
    plt.close()


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def override_config(config, args):
    """Override parts of config with user args (if provided)."""
    # Training dataset overrides
    if args.test_images is not None:
        config["test_dataset"]["dataset"]["args"]["root_path_1"] = args.test_images
    if args.test_labels is not None:
        config["test_dataset"]["dataset"]["args"]["root_path_2"] = args.test_labels

    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default="/data1/zb2023388025/FewShotCryoSAM/configs/cod-sam-vit-l-1008.yaml")
    parser.add_argument('--model',
                        default="/data1/zb2023388025/FewShotCryoSAM/checkpoint-4/save_10345/_cod-sam-vit-l-1008/model_epoch_best.pth", help='path to  the trained model')
    parser.add_argument('--shot', type=int, default=4, choices=[1, 5, 10], required=False,
                        help='Number of shots for few-shot training (1, 5, or 10)')
    parser.add_argument('--protein_name', default='10345', help='EMPAIR ID of the protein')
    parser.add_argument('--particle_radius', type=int, default=20, help='radius of the particle for given protein having images of size (1024, 1024)')
    parser.add_argument('--org_image_size', type=int, nargs=2, default=[3838, 3710], help='size of original images')
    parser.add_argument('--output_dir', default='./checkpoint-4-results/data_outputs_10345',
                        help='save the output images and information')

    # Arguments for test images and labels
    parser.add_argument('--test_images', type=str,
                        default="/data1/zb2023388025/FewShotCryoSAM/data-4/10345/test/images",
                        help="Path to test/images")
    parser.add_argument('--test_labels', type=str,
                        default="/data1/zb2023388025/FewShotCryoSAM/data-4/10345/test/masks",
                        help="Path to test/labels")

    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    config = override_config(config, args)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device

    # Access the image size as a tuple
    image_size = tuple(args.org_image_size)

    spec = config['test_dataset']
    dataset = datasets.make(spec['dataset'])
    dataset = datasets.make(spec['wrapper'], args={'dataset': dataset})
    loader = DataLoader(dataset, batch_size=spec['batch_size'],
                        num_workers=1, shuffle=False)




    # model = models.make(config['model'])
    # sam_checkpoint = torch.load(args.model, map_location='cpu')

    # # Extract model state dict from checkpoint
    # if isinstance(sam_checkpoint, dict) and 'model' in sam_checkpoint:
    #     # If checkpoint is a dictionary containing 'model' key
    #     model_state_dict = sam_checkpoint['model']
    # else:
    #     # If checkpoint is directly the state dict
    #     model_state_dict = sam_checkpoint

    # # Load the model state dict
    # model.load_state_dict(model_state_dict, strict=True)

    model = models.make(config['model']).cuda()   
    print(f"Loading checkpoint from {args.model}...")
    checkpoint = torch.load(args.model, map_location='cuda:0')
    
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict, strict=True)
    print("Model loaded successfully.")




    shot_dir = f'{args.shot}_shot'
    protein_path = os.path.join(args.output_dir, shot_dir, args.protein_name)
    os.makedirs(protein_path, exist_ok=True)

    save_dir = os.path.join(protein_path, 'micrographs_outputs')
    os.makedirs(save_dir, exist_ok=True)

    star_file = os.path.join(protein_path, f'{args.protein_name}_star_file.star')

    with open(star_file, 'w', newline='') as star_file:
        star_writer = csv.writer(star_file, delimiter=' ')
        star_writer.writerow([])
        star_writer.writerow(["data_"])
        star_writer.writerow([])
        star_writer.writerow(["loop_"])
        star_writer.writerow(["_rlnMicrographName", "#1"])
        star_writer.writerow(["_rlnCoordinateX", "#2"])
        star_writer.writerow(["_rlnCoordinateY", "#3"])
        star_writer.writerow(["_rlnDiameter", "#4"])

        all_metrics, average_metrics = eval_psnr(args, loader=loader, model=model, star_writer=star_writer,
                                                 verbose=True, save_dir=save_dir, org_image_size=image_size)

        # Lists to hold the metrics for all images
        iou_list = []
        dice_list = []
        precision_list = []
        recall_list = []
        f1_list = []

        # Populate the metric lists from the per-image metrics
        for metric in all_metrics:
            iou_list.append(metric['iou'])
            dice_list.append(metric['dice'])
            precision_list.append(metric['precision'])
            recall_list.append(metric['recall'])
            f1_list.append(metric['f1'])

        # Save individual image metrics and lists of metrics to the same file
        save_metrics_to_file(all_metrics, average_metrics, iou_list, dice_list, precision_list, recall_list,
                             f1_list, os.path.join(protein_path, 'all_metrics.txt'))

        # Print average metrics
        print('Average Test Metrics:')
        for key, value in average_metrics.items():
            print(f'{key.capitalize()}: {value:.4f}')