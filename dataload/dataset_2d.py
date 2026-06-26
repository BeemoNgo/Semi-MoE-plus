import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import pywt
import random
from scipy.ndimage import distance_transform_edt as distance
from skimage import segmentation as skimage_seg
from skimage.morphology import dilation, disk
from skimage.morphology import skeletonize
from scipy.ndimage import distance_transform_edt

def compute_sdf(img_gt, eps=1e-6):
    """
    compute the signed distance map of binary mask
    input: segmentation, shape = (batch_size, x, y, z)
    output: the Signed Distance Map (SDM)
    sdf(x) = 0; x in segmentation boundary
             -inf|x-y|; x in segmentation
             +inf|x-y|; x out of segmentation
    normalize sdf to [-1,1]
    """

    posmask = np.array(img_gt, dtype=bool)
    # (1) Degenerate cases: empty mask or full mask -> SDF undefined; return zeros
    fg = int(posmask.sum())
    if fg == 0 or fg == posmask.size:
        return torch.zeros_like(torch.from_numpy(posmask.astype(np.uint8)), dtype=torch.float32)

    negmask = ~posmask
    posdis = distance(posmask).astype(np.float32)
    negdis = distance(negmask).astype(np.float32)
    boundary = skimage_seg.find_boundaries(posmask, mode='inner').astype(np.uint8)

    # (2) Safe normalization (avoid division by zero)
    pos_den = (np.max(posdis) - np.min(posdis)) + eps
    neg_den = (np.max(negdis) - np.min(negdis)) + eps
    posdis = (posdis - np.min(posdis)) / pos_den
    negdis = (negdis - np.min(negdis)) / neg_den

    sdf = posdis - negdis
    sdf[boundary == 1] = 0.0

    # (3) Do NOT assert exact min/max, just clamp
    sdf = np.clip(sdf, -1.0, 1.0)

    return torch.tensor(sdf, dtype=torch.float32)

def get_gt_bnd(gt):
   gt = (np.array(gt) > 0).astype(np.uint8)
   bnd = np.zeros_like(gt, dtype=np.uint8)

   for j in range(1, gt.max() + 1):
       _gt = (gt == j).astype(np.uint8)
       _gt_dil = dilation(_gt, disk(2))
       bnd[_gt_dil - _gt == 1] = 1
   return torch.tensor(bnd, dtype=torch.float32)


def make_sam_label(
    img_tensor_cxhxw: torch.Tensor, sdf_hxw: torch.Tensor
) -> torch.Tensor:
    """
    Build SAM label as image-aware SDM: SAM = I * SDF
    - img_tensor_cxhxw: tensor in the SAME normalization you feed the model (C,H,W)
    - sdf_hxw: torch.float32 (H,W) from compute_sdf (already in [-1,1])
    Returns: torch.float32 (H,W)
    """
    if img_tensor_cxhxw.dim() != 3:
        raise ValueError(f"expect (C,H,W), got {img_tensor_cxhxw.shape}")
    C, H, W = img_tensor_cxhxw.shape
    if sdf_hxw.shape[-2:] != (H, W):
        raise ValueError(f"SDF shape {sdf_hxw.shape} mismatch image {(H,W)}")

    # If grayscale input C==1, just squeeze; else average to a luminance-like map
    if C == 1:
        img_hw = img_tensor_cxhxw[0]
    else:
        img_hw = img_tensor_cxhxw.mean(dim=0)

    sam = img_hw * sdf_hxw
    return sam.to(torch.float32)


def compute_sdt_target(mask_np, alpha=0.8, eps=1e-6):
    """
    mask_np: HxW np.uint8 {0,1}
    Returns: HxW float32 SDT in [0,1]
    E(x) = ( d(x, boundary) / (d(x, boundary) + d(x, skeleton)) )^alpha
    boundary: mask XOR eroded(mask)
    skeleton: skeletonize(mask)
    """
    m = (mask_np > 0).astype(np.uint8)
    if m.sum() == 0:
        return np.zeros_like(m, dtype=np.float32)

    # boundary
    from scipy.ndimage import binary_erosion
    er = binary_erosion(m, iterations=1, border_value=0)
    boundary = (m ^ er).astype(np.uint8)

    # skeleton
    skel = skeletonize(m.astype(bool)).astype(np.uint8)

    # distances
    # d to boundary -> distance of foreground pixels to boundary; for background set 0
    d_b = distance_transform_edt(m) - distance_transform_edt(er)  # robust inner distance
    d_b = np.clip(d_b, 0, None)

    # distance to skeleton (within mask); outside set 0
    inv_skel = 1 - skel
    d_s = distance_transform_edt(inv_skel)  # distance to nearest skeleton pixel
    d_s[m == 0] = 0

    num = d_b
    den = d_s + d_b + eps
    E = (num / den) ** alpha
    E[m == 0] = 0.0  # background stays zero for stability
    return E.astype(np.float32)

def quantize_sdt_tensor(sdt_hw: torch.Tensor, mask_hw: torch.Tensor, K: int = 10) -> torch.Tensor:
    """
    sdt_hw: float32 in [0,1], shape HxW (after compute_sdt_target)
    mask_hw: long/bool HxW, foreground>0
    Returns: long HxW in {0..K} where K is background class (K+1 classes total)
    """
    # bins: [0, 0.1, 0.2, ..., 1.0]; map to 0..K-1
    q = torch.clamp((sdt_hw * K).long(), 0, K-1)  # HxW
    bg_class = K
    q[mask_hw == 0] = bg_class
    return q

class DatasetSemiMoE(Dataset):
    def __init__(self, data_dir, augmentation_1, normalize_1, sup=True, num_images=None, expert4_type='SDT', **kwargs):
        super(DatasetSemiMoE, self).__init__()

        img_paths_1 = []
        mask_paths = []

        image_dir_1 = data_dir + '/image'
        if sup:
            mask_dir = data_dir + '/mask'

        for image in os.listdir(image_dir_1):

            image_path_1 = os.path.join(image_dir_1, image)
            img_paths_1.append(image_path_1)

            if sup:
                mask_path = os.path.join(mask_dir, image)
                mask_paths.append(mask_path)

        if sup:
            assert len(img_paths_1) == len(mask_paths)

        if num_images is not None:
            len_img_paths = len(img_paths_1)
            quotient = num_images // len_img_paths
            remainder = num_images % len_img_paths

            if num_images <= len_img_paths:
                img_paths_1 = img_paths_1[:num_images]
            else:
                rand_indices = torch.randperm(len_img_paths).tolist()
                new_indices = rand_indices[:remainder]

                img_paths_1 = img_paths_1 * quotient
                img_paths_1 += [img_paths_1[i] for i in new_indices]

                if sup:
                    mask_paths = mask_paths * quotient
                    mask_paths += [mask_paths[i] for i in new_indices]

        self.img_paths_1 = img_paths_1
        self.mask_paths = mask_paths
        self.augmentation_1 = augmentation_1
        self.normalize_1 = normalize_1
        self.sup = sup
        self.expert4_type = expert4_type
        self.kwargs = kwargs

    def __getitem__(self, index):

        img_path_1 = self.img_paths_1[index]
        img_1 = Image.open(img_path_1)
        img_1 = np.array(img_1)


        if self.sup:
            mask_path = self.mask_paths[index]
            # mask = Image.open(mask_path)
            # mask = np.array(mask)
            mask = np.array(Image.open(mask_path))
            mask = (mask > 0).astype(np.uint8)

            augment_1 = self.augmentation_1(image=img_1, mask=mask)
            img_1 = augment_1['image']
            mask_1 = augment_1['mask']

            normalize_1 = self.normalize_1(image=img_1, mask=mask_1)
            img_1 = normalize_1['image']
            mask_1 = normalize_1['mask'].long()
            # ---- guard tiny/degenerate masks (keep compute_sdf unchanged) ----
            mask_np = mask_1.cpu().numpy() if hasattr(mask_1, "cpu") else np.asarray(mask_1)
            mask_np = (mask_np > 0).astype(np.uint8)
            fg = int(mask_np.sum())
            fname = os.path.basename(mask_path)


            if fg == 0:
                # Case A: no gland at all -> segmentation trains on all-background mask
                sdf = torch.zeros_like(torch.from_numpy(mask_np), dtype=torch.float32)
                bnd = torch.zeros_like(torch.from_numpy(mask_np), dtype=torch.float32)

                if self.expert4_type == 'SAM':
                    expert4_label = torch.zeros_like(sdf)  # neutral SAM
                elif self.expert4_type == 'SDT':
                    K = 10
                    expert4_label = torch.full_like(torch.from_numpy(mask_np), fill_value=K, dtype=torch.long)  # neutral SDT

            elif fg == mask_np.size:
                # all-foreground degenerate (rare) -> also neutralize geometry
                sdf = torch.zeros_like(torch.from_numpy(mask_np), dtype=torch.float32)
                bnd = torch.zeros_like(torch.from_numpy(mask_np), dtype=torch.float32)
                if self.expert4_type == 'SAM':
                    expert4_label = torch.zeros_like(sdf)
                elif self.expert4_type == 'SDT':
                    K = 10
                    expert4_label = torch.full_like(torch.from_numpy(mask_np), fill_value=K, dtype=torch.long)

            elif fg < 50:
                print(f"[warn] tiny mask skipped for SDF: {fname} (fg={fg})")
                sdf = torch.zeros_like(torch.from_numpy(mask_np), dtype=torch.float32)
                bnd = torch.zeros_like(torch.from_numpy(mask_np), dtype=torch.float32)
                if self.expert4_type == 'SAM':
                    expert4_label = torch.zeros_like(sdf)
                elif self.expert4_type == 'SDT':
                    K = 10
                    expert4_label = torch.full_like(torch.from_numpy(mask_np), fill_value=K, dtype=torch.long)

            else:
                sdf = compute_sdf(mask_np)
                bnd = get_gt_bnd(mask_np)
                if self.expert4_type == 'SAM':
                    img_chw = img_1
                    expert4_label = make_sam_label(img_chw, sdf)
                elif self.expert4_type == 'SDT':
                    sdt_np = compute_sdt_target(mask_np)
                    sdt = torch.from_numpy(sdt_np).to(torch.float32)
                    K = 10
                    expert4_label = quantize_sdt_tensor(sdt, (mask_1 > 0).to(torch.bool), K=K)
            # ---------------------------------------------------------------

            sampel = {
                'image': img_1,
                'mask': mask_1,
                'SDF': sdf,
                'expert4': expert4_label,
                'boundary': bnd,
                'ID': os.path.split(mask_path)[1]
            }

        else:
            augment_1 = self.augmentation_1(image=img_1)
            img_1 = augment_1['image']

            normalize_1 = self.normalize_1(image=img_1)
            img_1 = normalize_1['image']

            sampel = {'image': img_1, 'ID': os.path.split(img_path_1)[1]}

        return sampel

    def __len__(self):
        return len(self.img_paths_1)


def get_imagefolder(data_dir, data_transform_1, data_normalize_1, sup=True, num_images=None, **kwargs):
    dataset = DatasetSemiMoE(data_dir=data_dir,
                          augmentation_1=data_transform_1,
                          normalize_1=data_normalize_1,
                          sup=sup,
                          num_images=num_images,
                           **kwargs)
    return dataset