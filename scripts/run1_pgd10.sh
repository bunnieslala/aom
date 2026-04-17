# for trans_indx in 0 1 2 3 4 6 8 9 10 11 12
# do
    for num in 1 2 3 4 5 0
        do 
            CUDA_VISIBLE_DEVICES=7 python main.py -d ${num} -a aa -e 1 -l 1.2
        done
# done

# dataset_mapping = {
#     0:'imagenet',
#     1:'oxford_pets',
#     2:'dtd',
#     3:'oxford_flowers',
#     4:'ucf101',
#     5:'caltech101',
#     6:'fgvc',
#     7:'eurosat',
#     8:'food101',
#     9:'sun397',
#     10:'stanford_cars',
#     11:'cifar10',
#     12:'cifar100',
#     13:'stl10',
#     14:'pcam',
#     15:'caltech256',
#     16:'tinyimagenet'

# }

# trans_mapping = {
#     0: 'gaussian_noise',
#     1: 'shot_noise',
#     2: 'impulse_noise',
#     3: 'defocus_blur',
#     4: 'glass_blur',
#     5: None,
#     6: 'zoom_blur',
#     7: None,
#     8: 'frost',
#     9: 'fog',
#     10: 'brightness',
#     11: 'contrast',
#     12: 'elastic_transform',
#     # 13: 'pixelate',
#     # 14: 'jpeg_compression',
# }