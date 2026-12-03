# Manga Face Detection

Instance segmentation of character faces on manga pages with Mask R-CNN.

![Mask R-CNN face detections on a manga page, each face with its own mask and confidence score](docs/detection_example.png)

Off-the-shelf face detectors are trained on photos and fall apart on line art: huge eyes, no shading, faces cut off by panel borders. I wanted to see how far a small, hand-labeled dataset and a COCO-pretrained Mask R-CNN could get.

## What I did

1. **Collected the pages.** Scraped chapters of *Komi Can't Communicate*.
2. **Sampled pages to label.** Pulled 100 random pages instead of consecutive ones, so the labeled set isn't dominated by a few scenes.
3. **Labeled them myself** in [CVAT](https://www.cvat.ai/) and exported Pascal VOC XML.
4. **Built the dataset** with a 70/30 train/validation split, converting each bounding box into a mask.
5. **Fine-tuned Mask R-CNN** from COCO weights with a single `face` class, first with the Matterport Keras implementation and then ported to torchvision's `maskrcnn_resnet50_fpn` in PyTorch.

## Notebooks

| Notebook | What it does |
|---|---|
| [`01_data_preprocessing`](notebooks/01_data_preprocessing.ipynb) | Pairs images with their annotations and makes the train/test split |
| [`02_sample_pages_for_labeling`](notebooks/02_sample_pages_for_labeling.ipynb) | Randomly samples pages to send to CVAT |
| [`03_mask_rcnn_training_keras`](notebooks/03_mask_rcnn_training_keras.ipynb) | Original model: Matterport Mask R-CNN, training and inference (the image above) |
| [`04_mask_rcnn_pytorch`](notebooks/04_mask_rcnn_pytorch.ipynb) | PyTorch / torchvision version of the same pipeline |
| [`experiments/preprocess_annotations`](notebooks/experiments/preprocess_annotations.ipynb) | Annotation exploration and box/mask visualization |

## Running it

The manga pages, labels and weights are not in this repo. To run it on your own data, put Pascal VOC exports here:

```
data/komi_pascal/JPEGImages/   # page images
data/komi_pascal/Annotations/  # matching .xml files
weights/                       # pretrained / trained weights
```

```bash
pip install -r requirements.txt
jupyter lab notebooks/
```

## Next

This project is the starting point for a bigger one: a character-discovery model that finds and groups characters across whole chapters without labels (testing OWLv2 among others), then compares against a small hand-labeled subset. That work will get its own repo.

## Note on the images

Manga pages are © their publishers and are shown here only to illustrate model output. They are not redistributed as training data.
