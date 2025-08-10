import os
import os.path as osp
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from utils.data import build_dataset
import napari
from models import VQVAE, create_vqvae_and_gat

def prepare_model(vae_ckpt_path, gat_ckpt_path, device, model_depth):
    """Load VQVAE and GAT models."""
    patch_nums = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)

    vae, gat = create_vqvae_and_gat(
        V=4096, Cvae=32, ch=160, share_quant_resi=4,
        device=device, patch_nums=patch_nums,
        num_classes=1000, depth=model_depth,
        shared_aln=False,
    )

    vae.load_state_dict(torch.load(vae_ckpt_path, map_location='cpu'), strict=True)
    checkpoint = torch.load(gat_ckpt_path, map_location='cpu')
    gat.load_state_dict(checkpoint, strict=False)

    vae.eval()
    gat.eval()
    for p in vae.parameters(): p.requires_grad_(False)
    for p in gat.parameters(): p.requires_grad_(False)

    return vae, gat


def set_seed(seed):
    """Ensure reproducibility."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def generate_images(vae, output_dir, data_path='../dataset/multimodal/ACRIN', device='cuda'):
    """Generate synthetic images and save one .npy file per class."""
    os.makedirs(output_dir, exist_ok=True)

    num_classes, dataset_train, dataset_val = build_dataset(
        data_path,256)

    ld_val = DataLoader(
        dataset_val,
        num_workers=0,
        pin_memory=True,
        shuffle=False,
        drop_last=False,
    )
    for a in ld_val:
        img = torch.swapaxes(a[0],1,2).to(device)
        out = vae(img)
        print("mse", torch.nn.functional.mse_loss(img, out[0]))
        viz = torch.concat([img[0],out[0][0]])
        viewer = napari.view_image(viz.cpu().numpy())
        napari.run()

        break


def main():
    ##################################
    # Configurations
    ##################################
    ep = 'ep500'  # Epoch identifier
    model_depth = 16
    num_images_per_class = 10
    batch_size = 1
    total_classes = 1
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg_scale = 1.5  # Classifier-free guidance

    base_dir = './fedGAT_output'
    vae_ckpt_path = './vae_ch160v4096z32.pth'

    gat_ckpt_path = osp.join(base_dir, f'ar-ckpt-avg-{ep}.pth')
    output_dir = osp.join(base_dir, ep)

    ##################################
    # Prepare models
    ##################################
    print('[*] Preparing models...')
    vae, gat = prepare_model(vae_ckpt_path, gat_ckpt_path, device, model_depth)
    print('[*] Model preparation complete.')

    ##################################
    # Generate and save images
    ##################################
    print('[*] Starting image generation...')
    generate_images(
        vae=vae,
        output_dir=output_dir,
        device=device
    )
    print(f'[*] All images saved to {output_dir}')


if __name__ == '__main__':
    main()
