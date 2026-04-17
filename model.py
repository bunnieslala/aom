import torch
import clip
import torch.nn as nn
from tqdm import tqdm


pcam_clip_prompts = [
    "This is a photo of healthy lymph node tissue.",
    "This is a photo of lymph node tumor tissue."
]
class CustomCLIP(nn.Module):
    def __init__(self,
                 model,
                 data,
                 dataset_name,
                 cfg=None):
        super().__init__()

        self.cfg = cfg
        self.logit_scale = model.logit_scale

        self.model = model
        
        self.set_prompts(dataset_name, data)
        
    def set_prompts(self, dataset_name, data):

        if dataset_name == 'imagenet':
            clip_weights = clip_classifier(data.imagenet_classnames, data.imagenet_templates, self.model)
        elif dataset_name == 'pcam':
            texts = clip.tokenize(data.dataset.clip_prompts).cuda()
            clip_weights = self.model.encode_text(texts)
            clip_weights /= clip_weights.norm(dim=-1, keepdim=True)
            clip_weights = clip_weights.T
        else:
            clip_weights = clip_classifier(data.dataset.classnames, data.dataset.template, self.model)

        self.cls_tfeatures = clip_weights.to('cuda',dtype=torch.float32)

    def forward(self, image):
        image_features = self.model.encode_image(image).to('cuda',dtype=torch.float32)     
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()

        text_features = self.cls_tfeatures 
        logits = logit_scale * image_features @ text_features
        
        return logits


def clip_classifier(classnames, template, clip_model):
    with torch.no_grad():
        clip_weights = []

        for classname in tqdm(classnames):
            # Tokenize the prompts
            classname = classname.replace('_', ' ')
            texts = [t.format(classname) for t in template]
            texts = clip.tokenize(texts).cuda()
            # prompt ensemble for ImageNet
            class_embeddings = clip_model.encode_text(texts)
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            clip_weights.append(class_embedding)

        clip_weights = torch.stack(clip_weights, dim=1).cuda()
    return clip_weights