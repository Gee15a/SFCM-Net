import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR('best.pt') # select your model.pt path
    model.predict(source='/hy-tmp/ultralytics-main/Misdraw-M-ZY-4248-231024-0-4.png',
                  conf=0.5,
                  project='runs/detect',
                  name='MSCF-PAN',
                  save=True,
                  visualize=True # visualize model features maps
                  # line_width=2, # line width of the bounding boxes
                  # show_conf=False, # do not show prediction confidence
                  # show_labels=False, # do not show prediction labels
                  # save_txt=True, # save results as .txt file
                  # save_crop=True, # save cropped images with results
                  )
# from ultralytics import YOLO
# if __name__ == '__main__':
#     model = YOLO('v5m.pt') # select your model.pt path
#     model.predict(source='/hy-tmp/ultralytics-main/ThinPlace-O-ZY-RS21IM-231120-1-81.png',
#                   conf=0.5,
#                   project='runs/detect',
#                   name='v5m',
#                   save=True,
#                   visualize=False # visualize model features maps
#                   # line_width=2, # line width of the bounding boxes
#                   # show_conf=False, # do not show prediction confidence
#                   # show_labels=False, # do not show prediction labels
#                   # save_txt=True, # save results as .txt file
#                   # save_crop=True, # save cropped images with results
#                   )