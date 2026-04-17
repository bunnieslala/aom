from adv import Purify_CLIP
import torch
from utils.logger import setup_logger
import random
import argparse


dataset_mapping = {
    0:'imagenet',
    1:'oxford_pets',
    2:'dtd',
    3:'oxford_flowers',
    4:'ucf101',
    5:'caltech101',
    6:'fgvc',
    7:'eurosat',
    8:'food101',
    9:'sun397',
    10:'stanford_cars',
    11:'cifar10',
    12:'cifar100',
    13:'stl10',
    14:'pcam',
    15:'caltech256',
    16:'tinyimagenet'

}


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('-d','--dataset', dest='dataset',type=int, default=1, help='mapping to corresponding dataset')
    parser.add_argument('-a','--attack_type', dest='attack_type',type=str, default='pgd10', help='mapping to corresponding transform')
    parser.add_argument('-e','--eps', dest='eps',type=int, default=1, help='mapping to corresponding transform')
    parser.add_argument('-l','--alpha', dest='alpha',type=float, default=1.2, help='mapping to corresponding transform')
    parser.add_argument('-s','--sigma', dest='sigma',type=float, default=0.18, help='mapping to corresponding transform')

    args = parser.parse_args()

        # torch.cuda.set_device(7)

    attack_type = args.attack_type
    dataset = dataset_mapping[args.dataset]
    eps = args.eps/255
    alpha = args.alpha
    noise_sigma = args.sigma    # .08, .12, 0.18, 0.26, 0.38

    root_path = '/data0/guanbb/dataset'
    log_path = f"logs/{attack_type}/eps_{args.eps}/alpha={alpha}/sigma={noise_sigma}/log_{dataset}.txt"
    setup_logger(log_path)

    random.seed(1)
    torch.manual_seed(1)
    print(dataset)


    print(f"attack type : {attack_type}")
    print(f"alpha = : {alpha}")
    print(f"noise_sigma: {noise_sigma}")
    

    
    model = Purify_CLIP(root=root_path,dataset=dataset,attack_type=attack_type,eps=eps)
    
    # model.visualize_grad_cam()

    model.interpolate_smooth(batch_size=10,subset_size=-1,noise_sigma=noise_sigma,interpolate_alpha=alpha)
    
    print(dataset)
    print(f"attack type : {attack_type}")
    print(f"eps: {args.eps}_255")
    print(f"alpha = : {alpha}")
    print(f"noise_sigma: {noise_sigma}")

    # model.view_tne()
    

