#!/usr/bin/env python
# coding: utf-8

from ultralytics import YOLO
import cv2
import numpy as np
import time
from logging import getLogger
logger = getLogger('ultralytics')
logger.disabled = True

face_scale = 0.7

model = YOLO("yolov8n-face.pt")

cap = cv2.VideoCapture(0)

org_img_mask_f = cv2.imread("image/warai_layer_f.png", -1)
org_img_mask_b = cv2.imread("image/warai_layer_b.png", -1)
# org_img_mask_f = cv2.imread("image/taroman_f.png", -1)
# org_img_mask_b = cv2.imread("image/taroman_b.png", -1)
# org_img_mask_f = cv2.imread("image/meeting-icon.png", -1)
# org_img_mask_b = cv2.imread("image/meeting-icon-ring.png", -1)

start_time = time.time()

while True:
    ret, img_main = cap.read()
    results = model(img_main)

    for r in results:
        boxes_xyxy = r.boxes.numpy().xyxy
        # print(boxes_xyxy)
    
    # 顔認識できた場合に以下の処理を実施
    if r.boxes.numpy().cls.size > 0 and r.boxes.numpy().cls[0] == 0:

        h, w = r.boxes.numpy().orig_shape[:2]
        # print(h , w)

        for person in range(r.boxes.numpy().xyxy.shape[0]):
            # パターン1
            # boxes0  = 0.5*((1-face_scale)*boxes_xyxy[person][2]+(1+face_scale)*boxes_xyxy[person][0]) if 0.5*((1-face_scale)*boxes_xyxy[person][2]+(1+face_scale)*boxes_xyxy[person][0])>0 else 0
            # boxes1  = 0.5*((1-face_scale)*boxes_xyxy[person][3]+(1+face_scale)*boxes_xyxy[person][1]) if 0.5*((1-face_scale)*boxes_xyxy[person][3]+(1+face_scale)*boxes_xyxy[person][1])>0 else 0
            # boxes2  = boxes0 + face_scale*(boxes_xyxy[person][2] - boxes_xyxy[person][0]) if (boxes0 + face_scale*(boxes_xyxy[person][2] - boxes_xyxy[person][0]))<w else w
            # boxes3  = boxes1 + face_scale*(boxes_xyxy[person][3] - boxes_xyxy[person][1]) if (boxes1 + face_scale*(boxes_xyxy[person][3] - boxes_xyxy[person][1]))<h else h
            # パターン2
            # はみ出しありのときはこれ
            sqrt_l  = face_scale*((boxes_xyxy[person][2]-boxes_xyxy[person][0])**2+(boxes_xyxy[person][3]-boxes_xyxy[person][1])**2)**0.5
            boxes0  = 0.5*(boxes_xyxy[person][2]+boxes_xyxy[person][0])-sqrt_l if 0.5*(boxes_xyxy[person][2]+boxes_xyxy[person][0])-sqrt_l>0 else 0
            boxes1  = 0.5*(boxes_xyxy[person][3]+boxes_xyxy[person][1])-sqrt_l if 0.5*(boxes_xyxy[person][3]+boxes_xyxy[person][1])-sqrt_l>0 else 0
            boxes2  = 0.5*(boxes_xyxy[person][2]+boxes_xyxy[person][0])+sqrt_l if 0.5*(boxes_xyxy[person][2]+boxes_xyxy[person][0])+sqrt_l<w else w
            boxes3  = 0.5*(boxes_xyxy[person][3]+boxes_xyxy[person][1])+sqrt_l if 0.5*(boxes_xyxy[person][3]+boxes_xyxy[person][1])+sqrt_l<h else h
            # パターン3
            # boxes0  = boxes_xyxy[person][0]
            # boxes1  = boxes_xyxy[person][1]
            # boxes2  = boxes_xyxy[person][2]
            # boxes3  = boxes_xyxy[person][3]
        
            dsize_x = int(boxes2 - boxes0)
            dsize_y = int(boxes3 - boxes1)
            dsize   = max([dsize_x, dsize_y])
            dLoss   = abs(dsize_x-dsize_y)/dsize_x if dsize_x>dsize_y else abs(dsize_x-dsize_y)/dsize_y

            # 画面境界との間隔
            top = int(boxes1)
            bottom = (h - dsize_y) - top
            left = int(boxes0)
            right = (w - dsize_x) - left

            # 後方の画像を回転
            height = org_img_mask_b.shape[0]
            width = org_img_mask_b.shape[1]      
            center = (int(width/2), int(height/2))
            clock = time.time()
            # print(clock-start_time)
            angle = 0.08*360*(clock-start_time)
            scale = 1.0
            trans = cv2.getRotationMatrix2D(center, angle , scale)
            rot_img_mask_b = cv2.warpAffine(org_img_mask_b, trans, (width,height))
            # サイズ調整
            # はみ出しなし
            # resize_img_mask_f = cv2.resize(org_img_mask_f, (dsize_x, dsize_y))
            # resize_img_mask_b = cv2.resize(rot_img_mask_b, (dsize_x, dsize_y))
            # はみ出しあり
            box = [0, dsize, 0, dsize]  # img[top : bottom, left : right]
            if dsize_y>dsize_x:
                if boxes0 == 0:
                    box[2] = abs(dsize_x-dsize_y)
                elif boxes2 == w:
                    box[3] = dsize_x
                elif boxes0 != 0 and boxes2 != 0:
                    box[2] = int(0.5*abs(dsize_x-dsize_y))
                    box[3] = int(0.5*(dsize_y+dsize_x))
            if dsize_x>dsize_y:
                if boxes3 == h:
                    box[1] = dsize_y
                elif boxes1 == 0:
                    box[0] = abs(dsize_x-dsize_y)
                elif boxes0 != 0 and boxes1 != 0:
                    box[0] = int(0.5*(dsize_x+dsize_y))
                    box[1] = int(0.5*abs(dsize_x-dsize_y))
            
            resize_img_mask_fp3 = cv2.resize(org_img_mask_f, (dsize, dsize))
            resize_img_mask_bp3 = cv2.resize(rot_img_mask_b, (dsize, dsize))
            resize_img_mask_f  = resize_img_mask_fp3[box[0]:box[1],box[2]:box[3],:4]
            resize_img_mask_b  = resize_img_mask_bp3[box[0]:box[1],box[2]:box[3],:4]

            ##########################################

            # 画像のbgrとalphaを分離
            bgr_f = resize_img_mask_f[:, :, :3]
            alpha_f = resize_img_mask_f[:, :, 3] # アルファチャンネルはインデックス3
            bgr_b = resize_img_mask_b[:, :, :3]
            alpha_b = resize_img_mask_b[:, :, 3] # アルファチャンネルはインデックス3

            # 透明化をポジネガ用意
            thresh_value, alpha_thresholded_f = cv2.threshold(alpha_f, 1, 255, cv2.THRESH_BINARY)
            thresh_value, alpha_thresholded_b = cv2.threshold(alpha_b, 1, 200, cv2.THRESH_BINARY)
            re_alpha_thresholded_f = cv2.bitwise_not(alpha_thresholded_f)
            re_alpha_thresholded_b = cv2.bitwise_not(alpha_thresholded_b)

            # ポジネガのサイズがwebカメラに合うように補完
            leaf_mask_f    = cv2.copyMakeBorder(   alpha_thresholded_f, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0,0,0))
            leaf_mask_b    = cv2.copyMakeBorder(   alpha_thresholded_b, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0,0,0))
            re_leaf_mask_f = cv2.copyMakeBorder(re_alpha_thresholded_f, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(255,255,255))
            re_leaf_mask_b = cv2.copyMakeBorder(re_alpha_thresholded_b, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(255,255,255))
            resize_bgr_f   = cv2.copyMakeBorder(                 bgr_f, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0,0,0))
            resize_bgr_b   = cv2.copyMakeBorder(                 bgr_b, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0,0,0))
            # 配列のサイズ合わせ
            stack_mask_f    = np.stack([   leaf_mask_f,   leaf_mask_f,   leaf_mask_f], axis=2)
            stack_mask_b    = np.stack([   leaf_mask_b,   leaf_mask_b,   leaf_mask_b], axis=2)
            re_stack_mask_f = np.stack([re_leaf_mask_f,re_leaf_mask_f,re_leaf_mask_f], axis=2)
            re_stack_mask_b = np.stack([re_leaf_mask_b,re_leaf_mask_b,re_leaf_mask_b], axis=2)

            # 画像の切り抜き
            img_face_masked_f = cv2.bitwise_and(resize_bgr_f,stack_mask_f)
            img_face_masked_b = cv2.bitwise_and(resize_bgr_b,stack_mask_b)
            # 後方画像の範囲を黒染め
            if person==0:
                img_main_masked_b = cv2.bitwise_and(img_main, re_stack_mask_b)
            else:
                img_main_masked_b = cv2.bitwise_and(img_last, re_stack_mask_b)
            
            # 後方画像はめ込み
            img_last_b = cv2.bitwise_or(img_main_masked_b, img_face_masked_b)
            # 前方画像の範囲を黒染め
            img_main_masked_f = cv2.bitwise_and(img_last_b,re_stack_mask_f)
            # 前方画像はめ込み
            img_last_f = cv2.bitwise_or(img_main_masked_f, img_face_masked_f)
            img_last = img_last_f

            # お試しに顔認識している範囲を見える化
            # cv2.rectangle(img_last, (int(boxes_xyxy[person][0]), int(boxes_xyxy[person][1])), (int(boxes_xyxy[person][2]), int(boxes_xyxy[person][3])), (255, 255, 0))
    
    # 顔認識できない場合はWebカメラの画像をそのまま映す
    else:
        img_last = img_main.copy()

    cv2.imshow("Laughing man",img_last)
    
    # qキーでプログラムを終了する
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
        
cv2.destroyAllWindows()
cap.release()
