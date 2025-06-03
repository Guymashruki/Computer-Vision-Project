import pickle
#from unittest import result

import pandas as pd
from datetime import datetime
from collections import defaultdict
import copy
import datetime
import time
import numpy as np
import cv2
#from matplotlib import pyplot as plt
#import matplotlib
#from pandas.core import frame
#matplotlib.use('TkAgg')

from pathlib import Path
from sympy.physics.units import current
from ultralytics import YOLO
import os
import gdown
import params_links


# --------------------------------- Lab 4 ---------------------------------------------------------------------------
def build_detections_and_routine_map(tracked_objects, routine_map, width, height):
    detection_frame = np.zeros((height, width), dtype=np.float32)#detection_frame = np.zeros((height, width))שינתי במקום זה

     # please !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line! such that the detection frame is zeros array size as the original frame

    # go over all the tracked objects and:
    for track_object_index in tracked_objects.keys():

        (x_upper_left, y_upper_left, x_lower_right, y_lower_right) = tracked_objects[track_object_index]['bbox']

        # calculate w and h
        h = y_lower_right - y_upper_left
        w = x_lower_right - x_upper_left

        # set the current detection as np.ones by the size w,h
        detection = np.ones((h,w), dtype= np.float32)
        detection_frame[y_upper_left:y_lower_right,x_upper_left:x_lower_right]+=detection

        # create the detection frame by adding the detection at location x,y

        # create the routine map frame by adding the detection at location x,y
        routine_map[y_upper_left:y_lower_right,x_upper_left:x_lower_right] += detection

    return routine_map, detection_frame # כאן יש בעיה יש שגיאה שdetection_frame לא מוגדר


# --------------------------------- Lab 4 ---------------------------------------------------------------------------

# ---------------------------------------------------------lab3---------------------------------------------------
# סיימנו להשלים בעיה בresult
def run_main_routine_loop(video_path=None):
    # initialize the csv_filename, results, bbox_path, fame_counter variables
    csv_filename, results, bbox_path, fame_counter = init_system(video_path)

    for result in results:
        # Initialize dictionary to store tracked objects
        tracked_objects = {}

        # try to Read next frame from the video if fail than break
        try:
            #next(results)
            next_frame = next(results)
            fame_counter += 1
        except Exception as e:
            print(e)
            break

        # if first frame then
        if fame_counter == 1:
            # get the width and height from the shape of result.orig_img
            height, width, channels = result.orig_img.shape

            # save the first frame from result.orig_img as 'background.png'  using cv2.imwwrite
            cv2.imwrite('background.png',
                        result.orig_img)  # !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!!

            # Initialize routine routine_map as a frame of ones as size of the result.orig_img
            routine_map = np.ones((height, width),
                                  dtype=np.float32)  # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            # ---------------------------------------------------------lab4---------------------------------------------------

            # Initialize output video writer for anomaly_detection.mp4  width and height to be same as the video input
            fps = 30
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter('object_detection.mp4', fourcc, fps, (width, height))

        # Detect objects
        bboxes, labels, confidences = detect_objects(result)
        # --------------------------------- Lab 4 ---------------------------------------------------------------------------

        # Track objects
        tracked_objects = track_objects(result, bboxes, labels, confidences, tracked_objects, bbox_path)

        # build routine map
        routine_map, detection_frame = build_detections_and_routine_map(tracked_objects, routine_map, width, height)

        # show results (original frame, detection fame, noamalized routine_map as colormap_jet  # keep in comment for github
        # normalized_routine_map = cv2.normalize(routine_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        # colored_routine_map = cv2.applyColorMap(normalized_routine_map, cv2.COLORMAP_JET)
        # cv2.imshow('Frame', frame)
        # cv2.imshow('Detection', detection_frame.astype(np.uint8)*255)
        # cv2.imshow('Routine Map', colored_routine_map)

        # save detection frame to the output video
        # out.write(output_frame)
        # is pressed escape than break
        detection_frame = cv2.cvtColor((detection_frame * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        out.write(detection_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Save routine_map.pkl
    with open('routine_map.pkl', 'wb') as f:
        pickle.dump(routine_map, f)

    out.release()
    cv2.destroyAllWindows()

    # --------------------------------- Lab 4 ---------------------------------------------------------------------------


pass

# -*------------------------------------------------------ Lab 5 -----------------------------------------------------
# פונקציה הושלמה
def anomaly_detection(tracked_objects=None, routine_map=None, result=None, height=None, width=None, out=None):
    # Create probability map (normalized routine map by dividing each pixel by its maximum global value)
    probability_map = routine_map/np.max(routine_map)

    # initialize the current_frame_detections as a zeros frame
    _, detection_frame = build_detections_and_routine_map(tracked_objects, routine_map, width, height)

    # create prediction_map as a multiplication between normalized motion frame and probability map
    prediction_map = detection_frame*probability_map
    # set pixel to 1 if prediction_map is equal to zero
    prediction_map[prediction_map==0] =1
    # create log_likelihood_map by the following formula 10*logarithm(prediction map)
    log_likelihood_map = -np.log(prediction_map)
    # perform noise removal by morphological filters kernel_size_open = (3, 3) kernel_size_close = (10, 10)
    # הוסף פה את סינון הרעש:
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))# מהצאט לבדוק
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))# מהצאט לבדוק

    log_likelihood_map = cv2.morphologyEx(log_likelihood_map, cv2.MORPH_OPEN, kernel_open)# מהצאט לבדוק
    log_likelihood_map = cv2.morphologyEx(log_likelihood_map, cv2.MORPH_CLOSE, kernel_close)# מהצאט לבדוק
    # go over all the tracked objects keys and for each key perform the following:
    for track_object_index in tracked_objects.keys():
        # extract bounding box data
        (x_upper_left ,y_upper_left, x_lower_right, y_lower_right) = tracked_objects[track_object_index]['bbox']
        # calculate score as the mean score inside the bounding box
        score = np.min(log_likelihood_map[y_upper_left:y_lower_right,x_upper_left:x_lower_right])
        # add the score to the tracked objects
        tracked_objects[track_object_index]['score'] = score  # !!!!!!!!!!!fix this !!!!!!!!!!!!?

    # perform threshold on the log_likelihood_map (smaller than 2) equal to zero
    log_likelihood_map[log_likelihood_map<2]=0
    # create output frame by setting each pixel larger than zero to 255 and as uint8
    output_frame = ((log_likelihood_map>0)*255).astype(np.uint8)
    # write output video frame
    output_frame_display = cv2.cvtColor(output_frame, cv2.COLOR_GRAY2BGR)
    out.write(output_frame_display)

    # show results  # keep in comment for github
    # cv2.imshow('Frame', result.plot())
    # cv2.imshow('anomaly frame', output_frame)

    return tracked_objects


def run_main_anomaly_loop(video_name_routine=None):
    csv_filename, results, bbox_path, frame_counter = init_system(video_name_routine)

    #routine_map = 0  # !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line!!!! Read routine_map from routine_map.pkl
    #routine_map = np.zeros((720, 1280))  # התאימי לגודל של הסרטון שלך
    if os.path.exists(('routine_map.pkl'))==False:
        result = next(results)
        routine_map = np.ones((result.orig_img.shape[0], result.orig_img.shape[1]), dtype=np.float32)
        routine_map[0,0] =10
    else:
        with open('routine_map.pkl', 'rb') as f:
         routine_map = pickle.load(f)

    for result in results:
        # Initialize dictionary to store tracked objects
        tracked_objects = defaultdict(dict)

        # try to Read next frame from the video if fail than break
        try:
            #next(results) לפי הצאט לא צריך את זה כי זה מדלג על פריימים
            frame_counter += 1
        except Exception as e:
            print(e)
            break

        if frame_counter == 1:
            # get the height, and width, from the original frame
            height = result.orig_img.shape[0]
            width = result.orig_img.shape[1]


            # Initialize video_writer_ptr for anomaly_detection.mp4  width and height to be same as the video input
            fps = 30  # frame per second
            width = int(width)
            height = int(height)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out= cv2.VideoWriter('object_detection.mp4', fourcc, fps, (width, height))# היה כתוב לפני anomaly_detection.mp4 ושיניתי לפי הצאט ובגלל טסט 6


        # Detect objects
        bboxes, labels, confidences = detect_objects(result)

        # Track objects
        tracked_objects = track_objects(result=result,
                                        bboxes=bboxes,
                                        labels=labels,
                                        confidences=confidences,
                                        tracked_objects=tracked_objects,
                                        bbox_path=bbox_path,
                                        save_bbox_images=True)

        # detect anomaly
        tracked_objects = anomaly_detection(tracked_objects=tracked_objects,
                                            routine_map= routine_map,
                                            result=result,
                                            height=height,
                                            width=width,
                                            out=out)

        # --------------------------------- Lab 3 ---------------------------------------------------------------------------

        # append the new tracked_objects data frame to the CSV file using values of tracked_objects. no need to save header and index

        tracked_objects_df = pd.DataFrame(tracked_objects.values())
        tracked_objects_df.to_csv(csv_filename, mode='a', header=False, index=False)
        #save_tracked_objects_to_csv(tracked_objects,csv_filename = csv_filename)# כככה היה כתוב לאמיר בקוד אבל אין לי פונקציה כזאת
        # --------------------------------- Lab 3 ---------------------------------------------------------------------------

        # if pressed escape than break
        if cv2.waitKey(1) &0xFF == ord('q'):
             break
    # Release video capture and writer
    out.release()
    # Close all windows
    cv2.destroyAllWindows()
    pass


# --------------------------------- Lab 5 ---------------------------------------------------------------------------


def download_missing_video_files(video_link=None,
                                 video_name_routine=None):
    #if not os.path.exists(video_name_routine):
    gdown.download(video_link, video_name_routine)
    pass


# --------------------------------- Lab 3 ---------------------------------------------------------------------------
def detect_objects(result=None):
    bboxes = result.boxes.xyxy.numpy().astype(int).tolist()
    labels = result.boxes.cls.tolist()
    confidences = result.boxes.conf.tolist()
    return bboxes, labels, confidences


def track_objects(result=None, bboxes=None, labels=None, confidences=None, tracked_objects=None, bbox_path=None,
                  save_bbox_images=False):
    #tst = 1
    # extract the current_ids from the result,boxes.id only if its not None else currnet_id = -1
    if not (result.boxes.id is None):
        current_ids = result.boxes.id.tolist()
    else:
        current_ids = -1*len(bboxes) #הןספתי לפי הצאט למחוק במידת הצורך
    # go over all the bboxes and:

    for index, bbox in enumerate(bboxes):
        # extract x_upper_left, y_upper_left, x_lower_right, y_lower_right from the bounding box as numpy to list
        x_upper_left, y_upper_left, x_lower_right, y_lower_right = bbox
        # Extract tracked object information (track_id, object_name, time_date, confidence)
        (track_id, object_name, time_date, confidence) = (
        current_ids[index],
        result.names[int(labels[index])],# תיקנתי לבד היה לפניlabels[index]
        datetime.datetime.now().strftime("%Y-%m-%d__%H-%M-%S_%f"),
        result.boxes.conf[index]
        )
    # crop the bounding box from the frame
        cropped_image = result.orig_img[y_upper_left:y_lower_right, x_upper_left:x_lower_right, :]
    # resize the bounding box to 72X72 pixels
        cropped_image = cv2.resize(cropped_image, (72, 72))
    # bbox_image_path = ""
    # if save_bbox_images is True
        if save_bbox_images == True:
            # bounding box image name is the track_id_time_date.jpg
            bbox_image_name = f'{track_id}_{time_date}.jpg'
            # Save bounding box image to the bbox_path
            bbox_image_path = os.path.join(bbox_path, bbox_image_name)
            cv2.imwrite(bbox_image_path, cropped_image)
        else:
            bbox_image_path = ''
         # bbox_image_path equals empty string

         # Add tracked track_id, object_name, time_date, bbox_image_path confidence to a tracked_objects dictionary with the track_id as its key
        tracked_objects[track_id] = {
        'bbox': bbox,
        'track_id': track_id,
        "object_name": object_name,
        "time_date": time_date,
        "bbox_image_path": bbox_image_path,
        "confidence": confidence,

    }
    return tracked_objects
#

def init_system(video_path=None):
    # Initialize YOLOv8 model - name it "model" put in the weights of yolov8n.pt
    model = YOLO("yolov8n.pt")
    # set the results to be the model.track of the video_path with setting stream param to true
    #results = iter([0, 0])  # !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line
    results = model.track(source= video_path,stream = True)
    # set path for the bounding box images as ./bbox_images
    bbox_path = './bbox_images'
    # if bbox_path doesn't exists (using os.path.exists) then create bbox_path using os.path makeing dir
    if not os.path.exists(bbox_path):
        os.makedirs(bbox_path)
    ######################## tracker + detector + recognizer #############################
    csv_filename = 'tracked_objects.csv'  # !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line csv file name is tracked_objects.csv

    # if csv file exists then delete it (use os.path.exists and os.remove)
    if os.path.exists(csv_filename):
        os.remove(csv_filename)
    # create a list of csv_header with the following  'bbox', 'track_id', 'object_name', 'time_date',
    # 'bbox_image_path', 'confidence', 'score'
    csv_header =['bbox', 'track_id', 'object_name', 'time_date','bbox_image_path', 'confidence', 'score','tag']

    # Create a csv using pandas dataframe to_csv function, set the column names to be the csv_header list index False
    pd.DataFrame(columns=csv_header).to_csv(csv_filename,index=False)
    # set the frame_counter to zero
    frame_counter = 0
#
    return csv_filename, results, bbox_path, frame_counter


# ---------------------------------------------------------lab3---------------------------------------------------

##
# --------------------------------- Lab 2 -----------------------------------------
# define a function named hello_world
def hello_world():
    print("Hello World!")


pass
# (3)
# print "hello world!"

# (4) go to the git repo and find the problem!!!

# (5)change the code such that you will get 100 in your grade!
# --------------------------------- Lab 2 -----------------------------------------


if __name__ == "__main__":
    tst = 1
    # ---------------------------------  Lab 3 ------------------------------------------

    current_direcotry = os.getcwd()
    video_name_routine = os.path.join(current_direcotry, 'routine_frame.mp4')
    download_missing_video_files(video_name_routine=video_name_routine,
                                 video_link=params_links.routine_frame_link())
    run_main_routine_loop(video_name_routine)

    video_name_test = os.path.join(current_direcotry, 'test1.mp4')
    download_missing_video_files(video_name_routine=video_name_test,
                                 video_link=params_links.test1_link())
    run_main_anomaly_loop(video_name_test)
    # ---------------------------------  Lab 3 ------------------------------------------

    # ---------------------------------  Project  -----------------------------------------

    # video_name_routine = os.path.join(current_direcotry, 'grass_routine.mp4')
    # download_missing_video_files(video_name_routine=video_name_routine,
    #                              video_link=params_links.grass_routine_link())
    # run_main_routine_loop(video_name_routine)
    # video_name_test = os.path.join(current_direcotry, 'grass_anomaly.mp4')
    # download_missing_video_files(video_name_routine=video_name_test,
    #                              video_link=params_links.grass_anomaly_link())
    # run_main_anomaly_loop(video_name_test)
    # video_name_routine = os.path.join(current_direcotry, 'concrete_routine.mp4')
    # download_missing_video_files(video_name_routine=video_name_routine,
    #                              video_link=params_links.concrete_routine_link())
    # run_main_routine_loop(video_name_routine)
    # video_name_test = os.path.join(current_direcotry, 'concrete_anomaly.mp4')
    # download_missing_video_files(video_name_routine=video_name_test,
    #                              video_link=params_links.concrete_anomaly_link())
    # run_main_anomaly_loop(video_name_test)
    # video_name_routine = os.path.join(current_direcotry, 'hall_routine.mp4')
    # download_missing_video_files(video_name_routine=video_name_routine,
    #                              video_link=params_links.hall_routine_link())
    # run_main_routine_loop(video_name_routine)
    # video_name_test = os.path.join(current_direcotry, 'hall_anomaly.mp4')
    # download_missing_video_files(video_name_routine=video_name_test,
    #                              video_link=params_links.hall_anomaly_link())
    # run_main_anomaly_loop(video_name_test)
    # ---------------------------------  Project -----------------------------------------