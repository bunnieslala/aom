# for trans_indx in 0 1 2 3 4 6 8 9 10 11 12
# do
    for num in 11 12 13 14 15 16
        do 
            CUDA_VISIBLE_DEVICES=6 python main.py -d ${num} -a aa -l 1.2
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