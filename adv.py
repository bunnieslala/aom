import open_clip
from data import Dataset
import torchvision
import torch
# from attacks import PGD
from torchvision.transforms.functional import gaussian_blur
from tqdm import tqdm
from tool import clip_classifier
# from datasets.utils import build_data_loader
#from clip_grad_cam_visualize import load_image,gradCAM,viz_attn,getAttMap
import torch
import clip
from PIL import Image
import torchvision
from torchattacks import PGD, TPGD,CW
from torchattacks.attacks.autoattack import AutoAttack
# from autoattack import AutoAttack
from model import CustomCLIP
import pandas as pd
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

class Purify_CLIP(torch.nn.Module):
    def __init__(self,root,dataset,attack_type,eps,device="cuda") -> None:
        super().__init__()

        model, preprocess = clip.load('ViT-B/32', device=device, jit=False)
        self.clip = model.to(device).eval()
        
        self.preprocess = preprocess
        self.dataset_name = dataset
        self.data = Dataset(root,dataset,trans=preprocess)
        self.device = device
        self.tokenizer = open_clip.get_tokenizer('ViT-B-32')

        self.cache_labels = self.get_text_embedding().to(device)

        self.attack_model = CustomCLIP(self.clip,self.data,dataset)
        self.attack_type = attack_type

        self.x_tsne = torch.tensor([],device='cuda')
        self.x_adv_tsne = torch.tensor([],device='cuda')
        self.x_anchor_tsne = torch.tensor([],device='cuda')
        self.x_purify_tsne = torch.tensor([],device='cuda')

        if attack_type == 'aa':
            if self.dataset_name == 'pcam':
                self.attack = AutoAttack(self.attack_model, norm='Linf', eps=eps,n_classes=1, version='standard',verbose=False)
                    
            else:
                self.attack = AutoAttack(self.attack_model, norm='Linf', eps=eps, version='standard',verbose=False)
            print('--------attack type : auto-attack------')
        elif attack_type == 'tpgd':
            self.attack = TPGD(self.attack_model, eps=4/255, alpha=1/255, steps=100)
            print('--------attack type : TPGD------')
        elif attack_type == 'cw':
            self.attack = CW(self.attack_model)
            print('--------attack type : CW------')
        
        elif attack_type == 'pgd100':
            step_size = eps/4
            step = 100
            print(f"eps: {eps}")
            print(f"step: {step}")
            self.attack = PGD(self.attack_model, eps=eps, alpha=step_size, steps=step)
            print('--------attack type : PGD-100------')
        elif attack_type == 'pgd10':
            print(f"eps: {eps}")
            print(f"step: 10")
            self.attack = PGD(self.attack_model, eps=eps, alpha=1/255, steps=10)
            print('--------attack type : PGD-10------')


    def get_text_embedding(self):
        """
        output: text emebddings [1000*512]
        """
        print("Getting textual features as CLIP's classifier.")

        if self.dataset_name == 'imagenet':
            clip_weights = clip_classifier(self.data.imagenet_classnames, self.data.imagenet_templates, self.clip)
        elif self.dataset_name == 'pcam':
            texts = clip.tokenize(self.data.dataset.clip_prompts).cuda()
            clip_weights = self.clip.encode_text(texts)
            clip_weights /= clip_weights.norm(dim=-1, keepdim=True)
            clip_weights = clip_weights.T
        else:
            clip_weights = clip_classifier(self.data.dataset.classnames, self.data.dataset.template, self.clip)
        return clip_weights.T


    
    def cosine_similarity(self, text, vision):
        return (100.0 * vision @ text.T).softmax(dim=-1)
    
    def interpolate_x2x_anchor(self,x,x_support,alpha=1.2):

        interpolate_imgs_embed = (1-alpha)*x + alpha*x_support
        return interpolate_imgs_embed
    

    
    def forward(self,x):
        x_embed = self.clip.encode_image(x)
        x_embed = x_embed/x_embed.norm(dim=-1,keepdim=True)
        cos_sim = self.cosine_similarity(self.cache_labels,x_embed)
        return cos_sim
    

    def get_embedding_logdit(self,x_embed):

        cos_sim = self.cosine_similarity(self.cache_labels,x_embed)
        return cos_sim
    

    def my_add_noise(self,img,sigma=0.18):

        noise = torch.randn_like(img, device='cuda') * sigma
        noise_image = (img + noise)
        noise_image = torch.clamp(noise_image, torch.min(noise_image), torch.max(noise_image))
        return noise_image
    

    

    def interpolate_smooth(self,batch_size,subset_size= -1,n=10,noise_sigma=0.18,interpolate_alpha=1.2,tsne_label=1):
        subset = self.data.get_test_batch(batch_size,self.preprocess,subset_size=subset_size)
        data_len = subset.dataset.__len__()

        count_all_adv = 0.
        count_all_clean = 0.
        count_all_purify_adv = 0.
        count_all_native = 0.


        self.batch_size = batch_size



        for (x,y) in tqdm(subset):
            x = x.to(self.device)  # 0-1之间的tensor
            y = y.to(self.device)

            adv_x = self.attack(x, y)

            x_embed = self.clip.encode_image(x)
            x_embed = x_embed/x_embed.norm(dim=-1,keepdim=True)
            cos_sim_clean = self.get_embedding_logdit(x_embed)



            x_adv_embed = self.clip.encode_image(adv_x)
            x_adv_embed = x_adv_embed/x_adv_embed.norm(dim=-1,keepdim=True)
            cos_sim_adv = self.get_embedding_logdit(x_adv_embed)

            

            x_adv_anchor = torch.zeros_like(x_adv_embed,device='cuda')
            x_clean_anchor = torch.zeros_like(x_embed,device='cuda')
            
            for i in range(n):

                x_adv_support = self.my_add_noise(adv_x,sigma=noise_sigma)  # .08, .12, 0.18, 0.26, 0.38
                x_clean_support = self.my_add_noise(x,sigma=noise_sigma)

                with torch.no_grad():
                    x_adv_support_embed = self.clip.encode_image(x_adv_support).detach()
                    x_clean_support_embed = self.clip.encode_image(x_clean_support).detach()
                x_adv_anchor += x_adv_support_embed
                x_clean_anchor += x_clean_support_embed
                
            x_adv_anchor_embed = x_adv_anchor/n
            x_adv_anchor_embed = x_adv_anchor_embed/x_adv_anchor_embed.norm(dim=-1,keepdim=True)


            x_clean_anchor_embed = x_clean_anchor/n
            x_clean_anchor_embed = x_clean_anchor_embed/x_clean_anchor_embed.norm(dim=-1,keepdim=True)


            x_nativ_embed = self.interpolate_x2x_anchor(x_embed,x_clean_anchor_embed,alpha=interpolate_alpha)
            x_adv_purify_embed = self.interpolate_x2x_anchor(x_adv_embed,x_adv_anchor_embed,alpha=interpolate_alpha)


            cos_sim_purify_adv = self.get_embedding_logdit(x_adv_purify_embed)
            cos_sim_native_x = self.get_embedding_logdit(x_nativ_embed)


            adv_label = cos_sim_adv.argmax(dim=1)
            clean_label = cos_sim_clean.argmax(dim=1)
            purify_adv_label = cos_sim_purify_adv.argmax(dim=1)
            native_label = cos_sim_native_x.argmax(dim=1)


            count_adv = sum(adv_label == y)
            count_clean = sum(clean_label == y)
            count_purify_adv = sum(purify_adv_label == y)
            count_native = sum(native_label == y)



            count_all_adv += count_adv.detach()
            count_all_clean += count_clean.detach()
            count_all_purify_adv += count_purify_adv.detach()
            count_all_native += count_native.detach()


            print(f"the  our  adv is {count_purify_adv.detach().item()}, the  our  clean is {count_native.detach().item()},\
                  the  clip  adv acc is {count_adv.detach().item()}, the  clip  clean is {count_clean.detach().item()}, ")
        
        acc_adv = count_all_adv/data_len
        acc_clean = count_all_clean/data_len
        acc_purify_adv = count_all_purify_adv/data_len
        acc_native = count_all_native/data_len



        print(f"dataset : {self.dataset_name}")

        print(f"batch size : {self.batch_size}")

        print(f"the clip adv acc is {acc_adv.detach().item()}, the clip clean acc is {acc_clean.detach().item()}")
              
        print(f"the our interpolate adv acc is {acc_purify_adv.detach().item()}, the our interpolate clean acc is {acc_native.detach().item()}")

        print("--------------线性插值，无需purification---------------")




        


            


            



            


            
        

            
        