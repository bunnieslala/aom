# for trans_indx in 0 1 2 3 4 6 8 9 10 11 12
# do
for sigma in 0.08 0.12 0.18 0.26 0.38
do
    CUDA_VISIBLE_DEVICES=4 python main.py -d 0 -a pgd100 -e 1 -l 1.2 -s ${sigma}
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

