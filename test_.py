from PIL import Image, ImageDraw, ImageFile
import glob
import os

margin=0.2

ImageFile.LOAD_TRUNCATED_IMAGES = True

marginBox=[(0, 0), (0.5-margin, 0), (0, 0.5-margin), (0.5-margin, 0.5-margin)]

def plottingBbox(imgs, savePath):
    for i, img in enumerate(imgs):
        rawImage=Image.open(img)
        imgShape=rawImage.size
        plottedImage=ImageDraw.Draw(rawImage)
        marginShape=[imgShape[0]*0.7, imgShape[1]*0.7]
        imgName=f"image_margin.png"
        for mb in marginBox:
            plottedImage.rectangle([(mb[0]*imgShape[0], mb[1]*imgShape[1]), (mb[0]*imgShape[0]+marginShape[0], mb[1]*imgShape[1]+marginShape[1])], outline="red", width=1)
        rawImage.save(
            fp=savePath+imgName,
            format="png"
        )

plottingBbox(["/home/lht/YOLO/raw.png"], "/home/lht/YOLO/")