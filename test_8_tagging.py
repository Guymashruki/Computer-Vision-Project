import pickle
import cv2
import gdown
# import matplotlib.pyplot as plt
# import matplotlib
# matplotlib.use('TkAgg')
import numpy as np
from main import run_main_anomaly_loop
from tagging import TaggingSystem
import pytest
import os
import params_links
import pandas

@pytest.mark.order(8)
@pytest.mark.parametrize("input_video_name, input_video_link, gt_csv_file_name, gt_csv_file_name_link, csv_output_file_name,"
                         " max_error, csv_input_file_name",
                         [('test1.mp4',
                           params_links.test1_link(),
                          'tagged_gt.csv',
                          params_links.csv_anomaly_link(),
                          'tagged.csv',
                           100,
                           "tracked_objects.csv")
                          ])
def test_check_created_csv_tag(input_video_name, input_video_link, gt_csv_file_name,
                               gt_csv_file_name_link, csv_output_file_name, max_error, csv_input_file_name):
    current_directory = os.getcwd()
    input_video_name = os.path.join(current_directory, input_video_name)

    # הורדת קבצים אם חסרים
    if not os.path.exists(input_video_name):
        gdown.download(input_video_link, input_video_name)
    if not os.path.exists(gt_csv_file_name):
        gdown.download(gt_csv_file_name_link, gt_csv_file_name)

    # טוען את קבצי האמת והפלט
    dataframe_gt = pandas.read_csv(gt_csv_file_name)
    dataframe = pandas.read_csv(csv_input_file_name)

    # ודא ששתי הטבלאות באותו גודל
    assert len(dataframe_gt) == len(
        dataframe), f"Number of rows mismatch: expected {len(dataframe_gt)}, got {len(dataframe)}"

    # ודא ששמות העמודות תואמות
    assert 'tag' in dataframe.columns, "'tag' column not found in output CSV"
    assert 'tag' in dataframe_gt.columns, "'tag' column not found in ground truth CSV"

    tags_gt = dataframe_gt['tag'].tolist()
    tags = dataframe['tag'].tolist()

    # בדיקה שורה-שורה
    differences = []
    for i, (gt, pred) in enumerate(zip(tags_gt, tags)):
        if gt != pred:
            differences.append((i, gt, pred))

    # הדפסת הבדלים אם יש
    if differences:
        for idx, gt, pred in differences:
            print(f"Row {idx}: expected tag '{gt}', got '{pred}'")

    assert len(
        differences) <= max_error, f"Found {len(differences)} mismatches, which exceeds max allowed ({max_error})"