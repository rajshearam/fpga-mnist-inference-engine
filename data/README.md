Only the MNIST **test set** (10,000 images and labels) is included, so that
`analysis/verify_integer_model.py` runs without any download. The 60,000-image
training set is downloaded automatically by `build_variant.py` (torchvision).

MNIST: Yann LeCun, Corinna Cortes and Christopher J. C. Burges,
http://yann.lecun.com/exdb/mnist/
