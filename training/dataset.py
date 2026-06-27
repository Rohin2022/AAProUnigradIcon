import torch
import os
import torch.nn.functional as F
import random
import numpy as np
import itk
import glob
import SimpleITK as sitk
from tqdm import tqdm

DATASET_DIR = "/projects/bodymaps/Rohin/AAProUniGradICONTrain/data"


class L2rAbdomenDataset(torch.utils.data.Dataset):
    def __init__(
            self,
            data_path=f"{DATASET_DIR}/AbdomenCTCT",
            data_num=1000,
            desired_shape=None,
            device="cpu"
    ):
        cases = list(map(lambda x: os.path.join(f"{data_path}/imagesTr", x), os.listdir(f"{data_path}/imagesTr/")))
        self.imgs = []
        print("Processing L2R Abdomen data.")
        for i in tqdm(range(len(cases))):
            case_path = cases[i]
            self.imgs.append(self.process(torch.tensor(np.asarray(itk.imread(case_path)))[None, None], desired_shape, device)[0])
        
        self.img_num = len(self.imgs)

        self.data_num = data_num
        
    def process(self, img, desired_shape=None, device="cpu"):
        img = img.to(device)
        img = (torch.clip(img.float(), -1000, 1000)+1000)/2000
        if desired_shape is not None:
            img = F.interpolate(img, desired_shape, mode="trilinear") 
        return img.cpu()
    
    def __len__(self):
        return self.data_num
    
    def __getitem__(self, idx):
        idx_a = random.randint(0, self.img_num - 1)
        idx_b = random.randint(0, self.img_num - 1)
        img_a = self.imgs[idx_a]
        img_b = self.imgs[idx_b]
        return img_a, img_b
    
